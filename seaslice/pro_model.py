"""
SeaSlice-Pro (<=300K params):
Physics-Factorized Bilateral Grid + Confidence Blender + 3-Scale Spectral-Spatial U-Refiner.

Stage 1 (c=32, grid=32x32x12): Low-res (256->32) DW-Conv encoder predicts a fused 4-ch bilateral
  grid (1-ch z + 3-ch sparse delta) + 9 global optical scalars (beta_D, beta_B, B_inf), sliced
  in one F.grid_sample and inverted in fp32 (t_min=0.10) -> J_phys_c = clamp(J_phys, 0, 1).
  A learned Physics Confidence Blender mixes J_phys_c and img cleanly.
Stage 2 (c=[32, 48, 64], H -> H/2 -> H/4): 3-Scale Native-Resolution Refiner with
  large-kernel Gain-FiLM NAFBlocks (dw_k=3,5,5), Cross-Stage Water Context Skip, and
  Fourier SpectralBlocks (rfft2/irfft2) at H/2 and H/4 for 100% global receptive field.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import fourier

from .model import DWBlock, Down, slice_grid


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand = x.new_empty(shape).bernoulli_(keep)
        return x * (rand / keep)


class FastLN2d(nn.Module):
    def __init__(self, c: int, eps: float = 1e-6):
        super().__init__()
        self.c = c
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(
            x.permute(0, 2, 3, 1), (self.c,), self.weight, self.bias, self.eps
        ).permute(0, 3, 1, 2)


class SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    def __init__(self, c: int, dw_k: int = 3, dw_expand: int = 2, ffn_expand: int = 2, drop_path: float = 0.0):
        super().__init__()
        dw_c = c * dw_expand
        self.norm1 = FastLN2d(c)
        self.conv1 = nn.Conv2d(c, dw_c, 1)
        self.conv2 = nn.Conv2d(dw_c, dw_c, dw_k, 1, dw_k // 2, groups=dw_c)
        self.sg = SimpleGate()
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1))
        self.conv3 = nn.Conv2d(c, c, 1)

        ffn_c = c * ffn_expand
        self.norm2 = FastLN2d(c)
        self.conv4 = nn.Conv2d(c, ffn_c, 1)
        self.conv5 = nn.Conv2d(c, c, 1)

        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv2(self.conv1(self.norm1(x)))
        y = self.sg(y)
        y = y * self.sca(y)
        y = x + self.drop_path(self.conv3(y) * self.beta)
        z = self.sg(self.conv4(self.norm2(y)))
        return y + self.drop_path(self.conv5(z) * self.gamma)


class GainNAFBlock(nn.Module):
    def __init__(self, c: int, dw_k: int = 3, dw_expand: int = 2, ffn_expand: int = 2, drop_path: float = 0.0):
        super().__init__()
        self.norm1 = FastLN2d(c)
        self.film = nn.Conv2d(3, 2 * c, 1)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

        dw_c = c * dw_expand
        self.conv1 = nn.Conv2d(c, dw_c, 1)
        self.conv2 = nn.Conv2d(dw_c, dw_c, dw_k, 1, dw_k // 2, groups=dw_c)
        self.sg = SimpleGate()
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1))
        self.conv3 = nn.Conv2d(c, c, 1)

        ffn_c = c * ffn_expand
        self.norm2 = FastLN2d(c)
        self.conv4 = nn.Conv2d(c, ffn_c, 1)
        self.conv5 = nn.Conv2d(c, c, 1)

        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, log_gain_s: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(log_gain_s).chunk(2, dim=1)
        xn = self.norm1(x) * (1.0 + gamma) + beta
        y = self.sg(self.conv2(self.conv1(xn)))
        y = y * self.sca(y)
        y = x + self.drop_path(self.conv3(y) * self.beta)
        z = self.sg(self.conv4(self.norm2(y)))
        return y + self.drop_path(self.conv5(z) * self.gamma)


class SpectralBlock(nn.Module):
    """Fourier Global Frequency Mixer operating on 2D rfft2 real/imag components."""

    def __init__(self, c: int, drop_path: float = 0.0):
        super().__init__()
        self.norm = FastLN2d(c)
        self.f1 = nn.Conv2d(2 * c, c, 1)
        self.f2 = nn.Conv2d(c, 2 * c, 1)
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        with torch.amp.autocast("cuda", enabled=False):
            xf = fourier.rfft2(self.norm(x).float(), norm="ortho")
            ri = torch.cat([xf.real, xf.imag], dim=1)
            ri = self.f2(F.gelu(self.f1(ri)))
            re, im = ri.chunk(2, dim=1)
            out = fourier.irfft2(torch.complex(re, im), s=(h, w), norm="ortho")
        return x + self.drop_path(out.to(x.dtype) * self.gamma)


def _pad_to_mult(x: torch.Tensor, mult: int = 4):
    _, _, h, w = x.shape
    ph = (mult - h % mult) % mult
    pw = (mult - w % mult) % mult
    if ph == 0 and pw == 0:
        return x, h, w
    return F.pad(x, (0, pw, 0, ph), mode="reflect"), h, w


class SeaSlicePro(nn.Module):
    def __init__(
        self,
        c: int = 32,
        c_ref: int = 32,
        grid_size: int = 32,
        grid_depth: int = 12,
        low_res: int = 256,
        t_min: float = 0.10,
        drop_path: float = 0.05,
        n_steps: int = 1,
    ):
        super().__init__()
        self.c = c
        self.c_ref = c_ref
        self.gh = self.gw = grid_size
        self.D = grid_depth
        self.low_res = low_res
        self.t_min = t_min
        self.n_steps = max(1, int(n_steps))

        # Stage 1: Proven DWBlock low-res encoder (256 -> 128 -> 64 -> 32)
        self.stem = nn.Conv2d(3, 16, 3, 2, 1)
        self.b1 = DWBlock(16)
        self.d2 = Down(16, c)
        self.b2 = DWBlock(c)
        self.d3 = Down(c, c)
        self.b3 = DWBlock(c)
        self.b4 = DWBlock(c)
        self.pool_grid = (
            nn.AdaptiveAvgPool2d((grid_size, grid_size))
            if grid_size != low_res // 8
            else nn.Identity()
        )

        # Fused 4-ch grid (1-ch z + 3-ch sparse delta) + 9 global optical scalars
        self.z_head = nn.Conv2d(c, grid_depth, 1)
        nn.init.constant_(self.z_head.bias, -1.5)
        self.res_head = nn.Conv2d(c, 3 * grid_depth, 1)
        nn.init.zeros_(self.res_head.weight)
        nn.init.zeros_(self.res_head.bias)

        self.glob = nn.Sequential(nn.Linear(c, c), nn.GELU(), nn.Linear(c, 9))
        with torch.no_grad():
            self.glob[-1].bias.copy_(
                torch.tensor([-0.5, -1.0, -1.2, -0.5, -1.0, -1.2, -1.5, -0.5, -0.5])
            )
        self.register_buffer("tt_offset", torch.zeros(9))

        # Edge-aware full-res guide map
        self.guide = nn.Sequential(
            nn.Conv2d(3, 3, 3, 1, 1, groups=3),
            nn.Conv2d(3, 12, 1),
            nn.GELU(),
            nn.Conv2d(12, 1, 1),
            nn.Sigmoid(),
        )

        # Physics Confidence Blender: alpha * J_phys_c + (1 - alpha) * img
        self.blender = nn.Conv2d(9, 3, 1)
        nn.init.zeros_(self.blender.weight)
        nn.init.constant_(self.blender.bias, 1.0)

        # Stage 2: 3-Scale Spectral-Spatial U-Refiner (c = [32, 48, 64] at [H, H/2, H/4])
        c0, c1, c2 = c_ref, (c_ref * 3) // 2, c_ref * 2
        self.intro = nn.Conv2d(9, c0, 3, 1, 1)

        self.enc0 = nn.ModuleList([GainNAFBlock(c0, dw_k=3, drop_path=0.0) for _ in range(2)])
        self.down01 = nn.Conv2d(c0, c1, 2, stride=2)

        self.enc1 = GainNAFBlock(c1, dw_k=5, drop_path=drop_path * 0.5)
        self.spec1_enc = SpectralBlock(c1, drop_path=drop_path * 0.5)
        self.down12 = nn.Conv2d(c1, c2, 2, stride=2)

        self.ctx_proj = nn.Conv2d(c, c2, 1)
        self.mid_naf = nn.ModuleList([GainNAFBlock(c2, dw_k=5, drop_path=drop_path) for _ in range(3)])
        self.mid_spec = nn.ModuleList([SpectralBlock(c2, drop_path=drop_path) for _ in range(2)])

        self.up21 = nn.Sequential(nn.Conv2d(c2, c1 * 4, 1), nn.PixelShuffle(2))
        self.fuse1 = nn.Conv2d(c1 * 2, c1, 1)
        self.dec1 = GainNAFBlock(c1, dw_k=5, drop_path=drop_path * 0.5)
        self.spec1_dec = SpectralBlock(c1, drop_path=drop_path * 0.5)

        self.up10 = nn.Sequential(nn.Conv2d(c1, c0 * 4, 1), nn.PixelShuffle(2))
        self.fuse0 = nn.Conv2d(c0 * 2, c0, 1)
        self.dec0 = nn.ModuleList([GainNAFBlock(c0, dw_k=3, drop_path=0.0) for _ in range(2)])

        self.outro = nn.Conv2d(c0, 3, 3, 1, 1)
        nn.init.zeros_(self.outro.weight)
        nn.init.zeros_(self.outro.bias)

        if self.n_steps > 1:
            self.step_fuse = nn.Conv2d(c0 * 2, c0, 1)
            with torch.no_grad():
                self.step_fuse.weight.zero_()
                self.step_fuse.weight[:c0, :c0, 0, 0].copy_(torch.eye(c0))
                self.step_fuse.bias.zero_()
            self.step_scale = nn.Parameter(torch.ones(self.n_steps, c0, 1, 1))
            with torch.no_grad():
                self.step_scale[1:].fill_(0.25)
            self.step_shift = nn.Parameter(torch.zeros(self.n_steps, c0, 1, 1))

    def estimate(self, img: torch.Tensor):
        x = F.interpolate(img, size=(self.low_res, self.low_res), mode="bilinear", align_corners=False)
        f = self.b1(self.stem(x))
        f = self.b2(self.d2(f))
        f = self.b4(self.b3(self.d3(f)))
        fg = self.pool_grid(f)
        b = img.shape[0]
        z_g = self.z_head(fg).view(b, 1, self.D, self.gh, self.gw)
        r_g = self.res_head(fg).view(b, 3, self.D, self.gh, self.gw)
        fused_grid = torch.cat([z_g, r_g], dim=1)

        p = self.glob(f.mean((2, 3))) + self.tt_offset
        beta_d = F.softplus(p[:, 0:3]) + 1e-3
        beta_b = F.softplus(p[:, 3:6]) + 1e-3
        b_inf = torch.sigmoid(p[:, 6:9])
        return fused_grid, (beta_d, beta_b, b_inf), f

    def forward(self, img: torch.Tensor):
        fused_grid, (beta_d, beta_b, b_inf), water_feat = self.estimate(img)
        g = self.guide(img)
        sliced = slice_grid(fused_grid, g)

        # Physics inversion strictly in float32
        with torch.amp.autocast("cuda", enabled=False):
            img_f = img.float()
            z = F.softplus(sliced[:, 0:1].float())
            delta = sliced[:, 1:4].float()
            bd = beta_d.float()[:, :, None, None]
            bb = beta_b.float()[:, :, None, None]
            binf = b_inf.float()[:, :, None, None]

            log_t = -bd * z
            t = torch.exp((log_t + delta).clamp(max=0.0)).clamp(min=self.t_min, max=1.0)
            back = binf * (1.0 - torch.exp(-bb * z))
            j_phys_c = ((img_f - back) / t).clamp(0.0, 1.0)
            log_gain = -torch.log(t)

        j_phys_c = j_phys_c.to(img.dtype)
        log_gain = log_gain.to(img.dtype)

        ref_in = torch.cat([j_phys_c, img, log_gain], dim=1)
        alpha = torch.sigmoid(self.blender(ref_in))
        j_base = alpha * j_phys_c + (1.0 - alpha) * img

        # Stage 2: 3-Scale Spectral-Spatial U-Refiner (optionally unrolled n_steps times)
        lg0, orig_h, orig_w = _pad_to_mult(log_gain, mult=4)
        lg1 = F.avg_pool2d(lg0, 2, 2)
        lg2 = F.avg_pool2d(lg1, 2, 2)

        j_cur = j_base
        prev_feat = None
        j_steps = []
        for s in range(self.n_steps):
            j_cur, prev_feat = self._run_stage2(
                j_cur, img, log_gain, water_feat, lg0, lg1, lg2, orig_h, orig_w, s, prev_feat
            )
            j_steps.append(j_cur)
        j_raw = j_cur

        aux = {
            "guide": g,
            "z": z,
            "T": t,
            "B": back,
            "delta": delta,
            "log_t": log_t,
            "beta_d": beta_d,
            "beta_b": beta_b,
            "b_inf": b_inf,
            "j_phys": j_phys_c,
            "j_base": j_base,
            "j_steps": j_steps,
            "j_raw": j_raw,
            "gate": alpha,
        }
        out = j_raw if self.training else j_raw.clamp(0.0, 1.0)
        return out, aux

    def _run_stage2(
        self,
        j_cur: torch.Tensor,
        img: torch.Tensor,
        log_gain: torch.Tensor,
        water_feat: torch.Tensor,
        lg0: torch.Tensor,
        lg1: torch.Tensor,
        lg2: torch.Tensor,
        orig_h: int,
        orig_w: int,
        step_idx: int = 0,
        prev_feat: torch.Tensor = None,
    ):
        ref_in = torch.cat([j_cur, img, log_gain], dim=1)
        ref_pad, _, _ = _pad_to_mult(ref_in, mult=4)

        x0 = self.intro(ref_pad)
        if self.n_steps > 1:
            if prev_feat is not None:
                x0 = self.step_fuse(torch.cat([x0, prev_feat], dim=1))
            x0 = x0 * self.step_scale[step_idx] + self.step_shift[step_idx]

        for blk in self.enc0:
            x0 = blk(x0, lg0)

        x1 = self.down01(x0)
        x1 = self.spec1_enc(self.enc1(x1, lg1))

        x2 = self.down12(x1)
        ctx = self.ctx_proj(F.interpolate(water_feat, size=x2.shape[-2:], mode="bilinear", align_corners=False))
        x2 = x2 + ctx

        x2 = self.mid_naf[0](x2, lg2)
        x2 = self.mid_spec[0](x2)
        x2 = self.mid_naf[1](x2, lg2)
        x2 = self.mid_spec[1](x2)
        x2 = self.mid_naf[2](x2, lg2)

        y1 = self.fuse1(torch.cat([self.up21(x2), x1], dim=1))
        y1 = self.spec1_dec(self.dec1(y1, lg1))

        y0 = self.fuse0(torch.cat([self.up10(y1), x0], dim=1))
        for blk in self.dec0:
            y0 = blk(y0, lg0)

        res = self.outro(y0)[:, :, :orig_h, :orig_w]
        return j_cur + res, y0
