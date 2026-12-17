"""
Exploratory Lightweight UIE Architectures (<= 300K parameters each):
  1. v6_wavelet_hvi (SeaSliceWaveletHVI):
       Lossless 2-Level 2D Haar DWT/IDWT + Perceptual Opponent Color-Intensity (HVI) Decoupling
       + Directional High-Frequency Detail Branch + H/4 Cross-Covariance Attention (MDTA).
  2. v7_implicit_spectral_hyper (SeaSliceImplicitSpectral):
       Continuous-Frequency Implicit Neural Wiener Filter (Rank-R coordinate-MLP PSF conditioned
       on Stage-1 water physics) + Water-Routed Dynamic Basis Convolutions (K=4 5x5 bases).
  3. v8_neural_lut_strip (SeaSliceNeuralLUT):
       Physics-Guided Spatial-Varying 3D Color LUT (M=6 13^3 basis LUTs blended by water state &
       pixel-wise range/context) + Anisotropic Underwater Strip-Attention (1x13 / 13x1 + HV Strip Pool).

All models reuse a compact Stage-1 Beer-Lambert bilateral physics front-end (~25K params)
for physical interpretability (z, T, B, j_phys) and 9-scalar test-time calibration compatibility.
"""
import math
from contextlib import nullcontext
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import DWBlock, Down, slice_grid
from .pro_model import DropPath, FastLN2d, GainNAFBlock, NAFBlock, SimpleGate, SpectralBlock, _pad_to_mult


class PhysicsFrontEnd(nn.Module):
    """Compact Stage-1 Beer-Lambert bilateral estimator (~25.5K params)."""

    def __init__(self, c: int = 32, grid_size: int = 32, grid_depth: int = 12, low_res: int = 256, t_min: float = 0.10):
        super().__init__()
        self.c = c
        self.gh = self.gw = grid_size
        self.D = grid_depth
        self.low_res = low_res
        self.t_min = t_min

        self.stem = nn.Conv2d(3, 16, 3, 2, 1)
        self.b1 = DWBlock(16)
        self.d2 = Down(16, c)
        self.b2 = DWBlock(c)
        self.d3 = Down(c, c)
        self.b3 = DWBlock(c)
        self.b4 = DWBlock(c)
        self.pool_grid = nn.AdaptiveAvgPool2d((grid_size, grid_size)) if grid_size != low_res // 8 else nn.Identity()

        self.z_head = nn.Conv2d(c, grid_depth, 1)
        nn.init.constant_(self.z_head.bias, -1.5)
        self.res_head = nn.Conv2d(c, 3 * grid_depth, 1)
        nn.init.zeros_(self.res_head.weight)
        nn.init.zeros_(self.res_head.bias)

        self.glob = nn.Sequential(nn.Linear(c, c), nn.GELU(), nn.Linear(c, 9))
        with torch.no_grad():
            self.glob[-1].bias.copy_(torch.tensor([-0.5, -1.0, -1.2, -0.5, -1.0, -1.2, -1.5, -0.5, -0.5]))

        self.guide = nn.Sequential(
            nn.Conv2d(3, 3, 3, 1, 1, groups=3),
            nn.Conv2d(3, 12, 1),
            nn.GELU(),
            nn.Conv2d(12, 1, 1),
            nn.Sigmoid(),
        )

        self.blender = nn.Conv2d(9, 3, 1)
        nn.init.zeros_(self.blender.weight)
        nn.init.constant_(self.blender.bias, 1.0)

    def forward(self, img: torch.Tensor, tt_offset: torch.Tensor):
        x = F.interpolate(img, size=(self.low_res, self.low_res), mode="bilinear", align_corners=False)
        f = self.b1(self.stem(x))
        f = self.b2(self.d2(f))
        f = self.b4(self.b3(self.d3(f)))
        fg = self.pool_grid(f)
        b = img.shape[0]
        z_g = self.z_head(fg).view(b, 1, self.D, self.gh, self.gw)
        r_g = self.res_head(fg).view(b, 3, self.D, self.gh, self.gw)
        fused_grid = torch.cat([z_g, r_g], dim=1)

        water_vec = f.mean((2, 3))
        p = self.glob(water_vec) + tt_offset
        beta_d = F.softplus(p[:, 0:3]) + 1e-3
        beta_b = F.softplus(p[:, 3:6]) + 1e-3
        b_inf = torch.sigmoid(p[:, 6:9])

        g = self.guide(img)
        sliced = slice_grid(fused_grid, g)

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
        alpha = torch.sigmoid(self.blender(torch.cat([j_phys_c, img, log_gain], dim=1)))
        j_base = alpha * j_phys_c + (1.0 - alpha) * img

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
            "gate": alpha,
        }
        return j_base, log_gain, f, water_vec, aux


# ==============================================================================
# Paradigm 1 (v6): Lossless 2D Haar Wavelet + Opponent Color-Luminance + MDTA
# ==============================================================================

def haar_dwt(x: torch.Tensor):
    """Orthonormal 2D Haar DWT: (B, C, H, W) -> (LL, LH, HL, HH) each (B, C, H/2, W/2)."""
    x00 = x[:, :, 0::2, 0::2]
    x01 = x[:, :, 0::2, 1::2]
    x10 = x[:, :, 1::2, 0::2]
    x11 = x[:, :, 1::2, 1::2]
    ll = 0.5 * (x00 + x01 + x10 + x11)
    lh = 0.5 * (x00 - x01 + x10 - x11)
    hl = 0.5 * (x00 + x01 - x10 - x11)
    hh = 0.5 * (x00 - x01 - x10 + x11)
    return ll, lh, hl, hh


def haar_idwt(ll: torch.Tensor, lh: torch.Tensor, hl: torch.Tensor, hh: torch.Tensor) -> torch.Tensor:
    """Exact inverse 2D Haar DWT via pixel_shuffle(2)."""
    x00 = 0.5 * (ll + lh + hl + hh)
    x01 = 0.5 * (ll - lh + hl - hh)
    x10 = 0.5 * (ll + lh - hl - hh)
    x11 = 0.5 * (ll - lh - hl + hh)
    stacked = torch.stack([x00, x01, x10, x11], dim=2).flatten(1, 2)
    return F.pixel_shuffle(stacked, 2)


def rgb_to_opponent(rgb: torch.Tensor) -> torch.Tensor:
    """Orthonormal RGB -> Opponent [Lum, Red-Green, Blue-Yellow] decoupling structure from cast."""
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    lum = (r + g + b) * (1.0 / math.sqrt(3.0))
    rg = (r - g) * (1.0 / math.sqrt(2.0))
    by = (r + g - 2.0 * b) * (1.0 / math.sqrt(6.0))
    return torch.cat([lum, rg, by], dim=1)


def opponent_to_rgb(opp: torch.Tensor) -> torch.Tensor:
    """Exact transpose inverse of rgb_to_opponent."""
    lum, rg, by = opp[:, 0:1], opp[:, 1:2], opp[:, 2:3]
    s3 = 1.0 / math.sqrt(3.0)
    s2 = 1.0 / math.sqrt(2.0)
    s6 = 1.0 / math.sqrt(6.0)
    r = lum * s3 + rg * s2 + by * s6
    g = lum * s3 - rg * s2 + by * s6
    b = lum * s3 - 2.0 * by * s6
    return torch.cat([r, g, b], dim=1)


class CrossCovMDTABlock(nn.Module):
    """Restormer-style Multi-Dconv Head Transposed Attention + GDFN in native bf16."""

    def __init__(self, c: int, num_heads: int = 4, ffn_expand: int = 2, drop_path: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.norm1 = FastLN2d(c)
        self.qkv = nn.Conv2d(c, c * 3, 1)
        self.qkv_dw = nn.Conv2d(c * 3, c * 3, 3, 1, 1, groups=c * 3)
        self.proj = nn.Conv2d(c, c, 1)
        self.temp = nn.Parameter(torch.ones(num_heads, 1, 1))

        ffn_c = c * ffn_expand
        self.norm2 = FastLN2d(c)
        self.ffn_in = nn.Conv2d(c, ffn_c, 1)
        self.ffn_dw = nn.Conv2d(ffn_c, ffn_c, 3, 1, 1, groups=ffn_c)
        self.sg = SimpleGate()
        self.ffn_out = nn.Conv2d(c, c, 1)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv_dw(self.qkv(self.norm1(x)))
        q, k, v = qkv.chunk(3, dim=1)
        hd = c // self.num_heads
        q = q.view(b, self.num_heads, hd, h * w)
        k = k.view(b, self.num_heads, hd, h * w)
        v = v.view(b, self.num_heads, hd, h * w)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temp
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).view(b, c, h, w)
        x = x + self.drop_path(self.proj(out))

        y = self.sg(self.ffn_dw(self.ffn_in(self.norm2(x))))
        return x + self.drop_path(self.ffn_out(y))


class DirectionalHFBlock(nn.Module):
    """Orientation-aware High-Frequency Wavelet subband mixer (LH, HL, HH) conditioned by LL illumination."""

    def __init__(self, c: int):
        super().__init__()
        self.c = c
        self.norm = FastLN2d(3 * c)
        self.lh_conv = nn.Conv2d(c, c, (1, 5), padding=(0, 2), groups=c)
        self.hl_conv = nn.Conv2d(c, c, (5, 1), padding=(2, 0), groups=c)
        self.hh_conv = nn.Conv2d(c, c, 3, padding=1, groups=c)
        self.ll_gate = nn.Sequential(nn.Conv2d(c, 3 * c, 1), nn.Sigmoid())
        self.pw1 = nn.Conv2d(3 * c, c, 1)
        self.pw2 = nn.Conv2d(c, 3 * c, 1)

    def forward(self, hf_cat: torch.Tensor, ll: torch.Tensor) -> torch.Tensor:
        hfn = self.norm(hf_cat)
        lh, hl, hh = hfn.chunk(3, dim=1)
        d = torch.cat([self.lh_conv(lh), self.hl_conv(hl), self.hh_conv(hh)], dim=1)
        d = d * self.ll_gate(ll)
        d = self.pw2(F.gelu(self.pw1(d)))
        return hf_cat + d


class SeaSliceWaveletHVI(nn.Module):
    """v6: Lossless 2D Haar Wavelet + Opponent Color-Intensity Dual-Branch Network (<= 300K)."""

    def __init__(self, c: int = 32, c_ref: int = 24, drop_path: float = 0.05):
        super().__init__()
        self.mode = "seaslice"
        self.register_buffer("tt_offset", torch.zeros(9))
        self.physics = PhysicsFrontEnd(c=c, grid_size=32, grid_depth=12, low_res=256)

        c0 = c_ref          # 24 at H
        c1 = c0 * 2         # 48 at H/2
        c2 = (c0 * 5) // 2  # 60 at H/4

        # Intro receives [J_base(3), img(3), Opp(J_base)(3), Opp(img)(3), log_gain(3)] = 15 ch
        self.intro = nn.Conv2d(15, c0, 3, 1, 1)
        self.enc0 = nn.ModuleList([GainNAFBlock(c0, dw_k=3, drop_path=0.0) for _ in range(2)])

        # Wavelet Level 1: H -> H/2 (LL1: c0->c1, HF1: 3*c0)
        self.ll1_proj = nn.Conv2d(c0, c1, 1)
        self.hf1_proj = nn.Conv2d(3 * c0, c1 * 3, 1)
        self.hf1_blk = DirectionalHFBlock(c1)
        self.enc1_ll = GainNAFBlock(c1, dw_k=3, drop_path=drop_path * 0.5)

        # Wavelet Level 2 on LL1: H/2 -> H/4 (LL2: c1->c2)
        self.ll2_proj = nn.Conv2d(c1 * 4, c2, 1)
        self.ctx_proj = nn.Conv2d(c, c2, 1)
        self.mid_blocks = nn.ModuleList([
            CrossCovMDTABlock(c2, num_heads=4, drop_path=drop_path),
            GainNAFBlock(c2, dw_k=5, drop_path=drop_path),
            CrossCovMDTABlock(c2, num_heads=4, drop_path=drop_path),
            GainNAFBlock(c2, dw_k=5, drop_path=drop_path),
        ])

        # Up Level 2 -> Level 1 via IDWT (predict LL2_delta + HF2_delta from bottleneck)
        self.ll2_to_sub = nn.Conv2d(c2, c1 * 4, 1)
        self.dec1_ll = GainNAFBlock(c1, dw_k=3, drop_path=drop_path * 0.5)
        self.hf1_dec = DirectionalHFBlock(c1)

        # Back from c1 -> c0 for exact IDWT(LL1, LH1, HL1, HH1) -> H
        self.ll1_unproj = nn.Conv2d(c1, c0, 1)
        self.hf1_unproj = nn.Conv2d(3 * c1, 3 * c0, 1)
        self.dec0 = nn.ModuleList([GainNAFBlock(c0, dw_k=3, drop_path=0.0) for _ in range(2)])

        # Dual RGB + Opponent reconstruction head
        self.out_rgb = nn.Conv2d(c0, 3, 3, 1, 1)
        self.out_opp = nn.Conv2d(c0, 3, 1)
        nn.init.zeros_(self.out_rgb.weight)
        nn.init.zeros_(self.out_rgb.bias)
        nn.init.zeros_(self.out_opp.weight)
        nn.init.zeros_(self.out_opp.bias)

    def forward(self, img: torch.Tensor):
        j_base, log_gain, water_feat, _, aux = self.physics(img, self.tt_offset)

        opp_base = rgb_to_opponent(j_base)
        opp_img = rgb_to_opponent(img)
        ref_in = torch.cat([j_base, img, opp_base, opp_img, log_gain], dim=1)
        ref_pad, orig_h, orig_w = _pad_to_mult(ref_in, mult=4)
        lg0, _, _ = _pad_to_mult(log_gain, mult=4)
        lg1 = F.avg_pool2d(lg0, 2, 2)
        lg2 = F.avg_pool2d(lg1, 2, 2)

        x0 = self.intro(ref_pad)
        for blk in self.enc0:
            x0 = blk(x0, lg0)

        # Level-1 Haar DWT
        ll1, lh1, hl1, hh1 = haar_dwt(x0)
        ll1 = self.enc1_ll(self.ll1_proj(ll1), lg1)
        hf1 = self.hf1_blk(self.hf1_proj(torch.cat([lh1, hl1, hh1], dim=1)), ll1)

        # Level-2 Haar DWT on LL1
        ll2, lh2, hl2, hh2 = haar_dwt(ll1)
        sub2 = torch.cat([ll2, lh2, hl2, hh2], dim=1)
        x2 = self.ll2_proj(sub2)
        x2 = x2 + self.ctx_proj(F.interpolate(water_feat, size=x2.shape[-2:], mode="bilinear", align_corners=False))

        x2 = self.mid_blocks[0](x2)
        x2 = self.mid_blocks[1](x2, lg2)
        x2 = self.mid_blocks[2](x2)
        x2 = self.mid_blocks[3](x2, lg2)

        # Reconstruct Level-1 LL via exact IDWT
        dsub2 = self.ll2_to_sub(x2)
        dll2, dlh2, dhl2, dhh2 = dsub2.chunk(4, dim=1)
        y_ll1 = haar_idwt(ll2 + dll2, lh2 + dlh2, hl2 + dhl2, hh2 + dhh2)
        y_ll1 = self.dec1_ll(y_ll1 + ll1, lg1)
        y_hf1 = self.hf1_dec(hf1, y_ll1)

        # Reconstruct Level-0 H via exact IDWT
        rec_ll1 = self.ll1_unproj(y_ll1)
        rec_lh1, rec_hl1, rec_hh1 = self.hf1_unproj(y_hf1).chunk(3, dim=1)
        y0 = x0 + haar_idwt(rec_ll1, rec_lh1, rec_hl1, rec_hh1)
        for blk in self.dec0:
            y0 = blk(y0, lg0)

        res_rgb = self.out_rgb(y0)[:, :, :orig_h, :orig_w]
        res_opp = opponent_to_rgb(self.out_opp(y0)[:, :, :orig_h, :orig_w])
        j_raw = j_base + res_rgb + res_opp
        aux["j_raw"] = j_raw
        out = j_raw if self.training else j_raw.clamp(0.0, 1.0)
        return out, aux


# ==============================================================================
# Paradigm 2 (v7): Continuous-Frequency Implicit Neural Wiener + Water HyperConv
# ==============================================================================

class ImplicitSpectralFilter(nn.Module):
    """
    True frequency-varying global Wiener deconvolution in 2D Fourier space.
    Synthesizes complex filter W(u, v | water) = sum_r w_{c,r}(water) * Phi_r(fx, fy, r)
    so every spatial frequency (u, v) gets an image-water-conditioned gain & phase shift.
    """

    def __init__(self, c: int, c_water: int = 32, rank: int = 8, drop_path: float = 0.0):
        super().__init__()
        self.c = c
        self.rank = rank
        self.norm = FastLN2d(c)
        self.freq_mlp = nn.Sequential(
            nn.Conv2d(4, 24, 1),
            nn.GELU(),
            nn.Conv2d(24, 2 * rank, 1),
        )
        self.water_router = nn.Sequential(
            nn.Linear(c_water, c_water),
            nn.GELU(),
            nn.Linear(c_water, c * rank),
        )
        nn.init.zeros_(self.water_router[-1].weight)
        nn.init.zeros_(self.water_router[-1].bias)
        self.post_mix = nn.Conv2d(c, c, 1)
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, water_vec: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        with torch.amp.autocast("cuda", enabled=False):
            xf = torch.fft.rfft2(self.norm(x).float(), norm="ortho")  # (B, C, H, Wf)
            wf = xf.shape[-1]

            fy = torch.fft.fftfreq(h, d=0.5, device=x.device, dtype=torch.float32)  # [-1, 1]
            fx = torch.fft.rfftfreq(w, d=0.5, device=x.device, dtype=torch.float32)  # [0, 1]
            gy, gx = torch.meshgrid(fy, fx, indexing="ij")
            rad = torch.sqrt(gx * gx + gy * gy + 1e-6) * (1.0 / math.sqrt(2.0))
            coord = torch.stack([gx, gy, gy.abs(), rad], dim=0).unsqueeze(0)  # (1, 4, H, Wf)

            phi = self.freq_mlp(coord).view(1, 2, self.rank, h, wf)  # real & imag bases
            w_cr = self.water_router(water_vec.float()).view(b, c, self.rank)  # (B, C, R)

            re_h = torch.einsum("bcr,rhw->bchw", w_cr, phi[0, 0])
            im_h = torch.einsum("bcr,rhw->bchw", w_cr, phi[0, 1])
            # Identity skip in complex frequency domain: H(u,v) = (1 + re_h) + i * im_h
            h_complex = torch.complex(1.0 + re_h, im_h)
            out = torch.fft.irfft2(xf * h_complex, s=(h, w), norm="ortho")

        out = self.post_mix(out.to(x.dtype))
        return x + self.drop_path(out * self.gamma)


class WaterDynamicNAFBlock(nn.Module):
    """
    NAFBlock whose K=4 depthwise 5x5 restoration kernels are dynamically assembled
    per-image from Stage-1's global water optical state via a single grouped conv2d.
    """

    def __init__(self, c: int, c_water: int = 32, dw_k: int = 5, k_bases: int = 4, drop_path: float = 0.0):
        super().__init__()
        self.c = c
        self.dw_k = dw_k
        self.k_bases = k_bases
        dw_c = c * 2

        self.norm1 = FastLN2d(c)
        self.film = nn.Conv2d(3, 2 * c, 1)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

        self.conv1 = nn.Conv2d(c, dw_c, 1)
        self.dw_bases = nn.Parameter(torch.randn(k_bases, dw_c, dw_k, dw_k) * (0.02))
        self.dw_bias = nn.Parameter(torch.zeros(k_bases, dw_c))
        self.router = nn.Sequential(nn.Linear(c_water, c_water), nn.GELU(), nn.Linear(c_water, k_bases))
        self.sg = SimpleGate()
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1))
        self.conv3 = nn.Conv2d(c, c, 1)

        self.norm2 = FastLN2d(c)
        self.conv4 = nn.Conv2d(c, c * 2, 1)
        self.conv5 = nn.Conv2d(c, c, 1)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, log_gain_s: torch.Tensor, water_vec: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        gamma, beta = self.film(log_gain_s).chunk(2, dim=1)
        xn = self.norm1(x) * (1.0 + gamma) + beta
        y = self.conv1(xn)  # (B, 2C, H, W)
        dw_c = y.shape[1]

        pi = F.softmax(self.router(water_vec), dim=-1).to(y.dtype)  # (B, K)
        out_y = 0
        for k in range(self.k_bases):
            yk = F.conv2d(
                y,
                self.dw_bases[k][:, None].to(y.dtype),
                self.dw_bias[k].to(y.dtype),
                stride=1,
                padding=self.dw_k // 2,
                groups=dw_c,
            )
            out_y = out_y + pi[:, k : k + 1, None, None] * yk
        y = out_y

        y = self.sg(y)
        y = y * self.sca(y)
        y = x + self.drop_path(self.conv3(y) * self.beta)
        z = self.sg(self.conv4(self.norm2(y)))
        return y + self.drop_path(self.conv5(z) * self.gamma)


class SeaSliceImplicitSpectral(nn.Module):
    """v7: Continuous-Frequency Implicit Neural Wiener Filter + Water-Routed Dynamic Hyper-Kernels (<= 300K)."""

    def __init__(self, c: int = 32, c_ref: int = 28, drop_path: float = 0.05):
        super().__init__()
        self.mode = "seaslice"
        self.register_buffer("tt_offset", torch.zeros(9))
        self.physics = PhysicsFrontEnd(c=c, grid_size=32, grid_depth=12, low_res=256)

        c0, c1, c2 = c_ref, (c_ref * 3) // 2, c_ref * 2  # [28, 42, 56]
        self.intro = nn.Conv2d(9, c0, 3, 1, 1)
        self.enc0 = nn.ModuleList([GainNAFBlock(c0, dw_k=3, drop_path=0.0) for _ in range(2)])
        self.down01 = nn.Conv2d(c0, c1, 2, stride=2)

        self.enc1 = WaterDynamicNAFBlock(c1, c_water=c, dw_k=5, k_bases=4, drop_path=drop_path * 0.5)
        self.spec1_enc = ImplicitSpectralFilter(c1, c_water=c, rank=6, drop_path=drop_path * 0.5)
        self.down12 = nn.Conv2d(c1, c2, 2, stride=2)

        self.ctx_proj = nn.Conv2d(c, c2, 1)
        self.mid_dyn = nn.ModuleList([
            WaterDynamicNAFBlock(c2, c_water=c, dw_k=5, k_bases=4, drop_path=drop_path) for _ in range(2)
        ])
        self.mid_spec = nn.ModuleList([
            ImplicitSpectralFilter(c2, c_water=c, rank=6, drop_path=drop_path) for _ in range(2)
        ])

        self.up21 = nn.Sequential(nn.Conv2d(c2, c1 * 4, 1), nn.PixelShuffle(2))
        self.fuse1 = nn.Conv2d(c1 * 2, c1, 1)
        self.dec1 = WaterDynamicNAFBlock(c1, c_water=c, dw_k=5, k_bases=4, drop_path=drop_path * 0.5)
        self.spec1_dec = ImplicitSpectralFilter(c1, c_water=c, rank=6, drop_path=drop_path * 0.5)

        self.up10 = nn.Sequential(nn.Conv2d(c1, c0 * 4, 1), nn.PixelShuffle(2))
        self.fuse0 = nn.Conv2d(c0 * 2, c0, 1)
        self.dec0 = nn.ModuleList([GainNAFBlock(c0, dw_k=3, drop_path=0.0) for _ in range(2)])

        self.outro = nn.Conv2d(c0, 3, 3, 1, 1)
        nn.init.zeros_(self.outro.weight)
        nn.init.zeros_(self.outro.bias)

    def forward(self, img: torch.Tensor):
        j_base, log_gain, water_feat, water_vec, aux = self.physics(img, self.tt_offset)
        ref_pad, orig_h, orig_w = _pad_to_mult(torch.cat([j_base, img, log_gain], dim=1), mult=4)
        lg0, _, _ = _pad_to_mult(log_gain, mult=4)
        lg1 = F.avg_pool2d(lg0, 2, 2)
        lg2 = F.avg_pool2d(lg1, 2, 2)

        x0 = self.intro(ref_pad)
        for blk in self.enc0:
            x0 = blk(x0, lg0)

        x1 = self.down01(x0)
        x1 = self.spec1_enc(self.enc1(x1, lg1, water_vec), water_vec)

        x2 = self.down12(x1)
        x2 = x2 + self.ctx_proj(F.interpolate(water_feat, size=x2.shape[-2:], mode="bilinear", align_corners=False))
        x2 = self.mid_spec[0](self.mid_dyn[0](x2, lg2, water_vec), water_vec)
        x2 = self.mid_spec[1](self.mid_dyn[1](x2, lg2, water_vec), water_vec)

        y1 = self.fuse1(torch.cat([self.up21(x2), x1], dim=1))
        y1 = self.spec1_dec(self.dec1(y1, lg1, water_vec), water_vec)

        y0 = self.fuse0(torch.cat([self.up10(y1), x0], dim=1))
        for blk in self.dec0:
            y0 = blk(y0, lg0)

        j_raw = j_base + self.outro(y0)[:, :, :orig_h, :orig_w]
        aux["j_raw"] = j_raw
        out = j_raw if self.training else j_raw.clamp(0.0, 1.0)
        return out, aux


# ==============================================================================
# Paradigm 3 (v8): Spatial-Varying 3D Color LUT + Anisotropic Strip-Attention
# ==============================================================================

class Spatial3DLUT(nn.Module):
    """
    M=6 basis 3D Color LUTs (13x13x13x3) blended both globally (by water optical state)
    and pixel-wise (by range z & local spatial features). Exact identity at init.
    """

    def __init__(self, m_luts: int = 6, dim: int = 13, c_water: int = 32):
        super().__init__()
        self.m_luts = m_luts
        self.dim = dim

        # Identity 3D LUT in (C=3, D=B, H=G, W=R) convention for F.grid_sample with coords=(R,G,B)*2-1
        coords_1d = torch.linspace(0.0, 1.0, dim)
        bb, gg, rr = torch.meshgrid(coords_1d, coords_1d, coords_1d, indexing="ij")
        id_lut = torch.stack([rr, gg, bb], dim=0)  # (3, D, H, W)
        self.register_buffer("id_lut", id_lut)

        # Zero-initialized residual basis LUTs so init output == input exactly
        self.lut_deltas = nn.Parameter(torch.zeros(m_luts, 3, dim, dim, dim))

        self.glob_w = nn.Sequential(nn.Linear(c_water, c_water), nn.GELU(), nn.Linear(c_water, m_luts))
        self.pix_w = nn.Sequential(
            nn.Conv2d(c_water + 1, 16, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(16, m_luts, 1),
        )

    def tv_loss(self) -> torch.Tensor:
        d = self.lut_deltas.float()
        tv_d = (d[:, :, 1:, :, :] - d[:, :, :-1, :, :]).pow(2).mean()
        tv_h = (d[:, :, :, 1:, :] - d[:, :, :, :-1, :]).pow(2).mean()
        tv_w = (d[:, :, :, :, 1:] - d[:, :, :, :, :-1]).pow(2).mean()
        return tv_d + tv_h + tv_w

    def forward(self, img_src: torch.Tensor, z: torch.Tensor, water_feat: torch.Tensor, water_vec: torch.Tensor):
        b, _, h, w = img_src.shape
        # Full M basis LUTs: (1, M*3, D, D, D)
        luts = (self.id_lut.unsqueeze(0) + self.lut_deltas).reshape(1, self.m_luts * 3, self.dim, self.dim, self.dim)
        # Pixel weights from low-res water_feat + range z -> upsample smoothly to (H, W)
        z_lr = F.interpolate(z.to(water_feat.dtype), size=water_feat.shape[-2:], mode="area")
        w_logits = self.pix_w(torch.cat([water_feat, z_lr], dim=1)) + self.glob_w(water_vec)[:, :, None, None]
        w_pix = F.softmax(F.interpolate(w_logits, size=(h, w), mode="bilinear", align_corners=False), dim=1)

        with torch.amp.autocast("cuda", enabled=False):
            # Coords (R, G, B) mapped [0,1] -> [-1,1] matching id_lut axes (W=R, H=G, D=B)
            grid = (img_src.float().clamp(0.0, 1.0).permute(0, 2, 3, 1) * 2.0 - 1.0).unsqueeze(1)  # (B, 1, H, W, 3)
            sampled = F.grid_sample(
                luts.float().expand(b, -1, -1, -1, -1),
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )[:, :, 0]  # (B, M*3, H, W)
            sampled = sampled.view(b, self.m_luts, 3, h, w)
            out = (sampled * w_pix.float().unsqueeze(2)).sum(dim=1).clamp(0.0, 1.0)
        return out.to(img_src.dtype)


class StripAttnBlock(nn.Module):
    """
    Anisotropic Underwater Strip-Attention:
      - 1x13 horizontal + 13x1 vertical depthwise strip convolutions
      - Full-image Hx1 and 1xW Axial Strip Pooling multiplicative attention field
    """

    def __init__(self, c: int, strip_k: int = 13, drop_path: float = 0.0):
        super().__init__()
        self.norm1 = FastLN2d(c)
        self.film = nn.Conv2d(3, 2 * c, 1)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

        self.pw_in = nn.Conv2d(c, c * 2, 1)
        pad = strip_k // 2
        self.h_dw = nn.Conv2d(c * 2, c * 2, (1, strip_k), padding=(0, pad), groups=c * 2)
        self.v_dw = nn.Conv2d(c * 2, c * 2, (strip_k, 1), padding=(pad, 0), groups=c * 2)
        self.sg = SimpleGate()

        # Full-image axial strip pooling attention
        self.pool_h_conv = nn.Conv2d(c, c, (7, 1), padding=(3, 0), groups=c)
        self.pool_w_conv = nn.Conv2d(c, c, (1, 7), padding=(0, 3), groups=c)
        self.strip_gate = nn.Sequential(nn.Conv2d(c, c, 1), nn.Sigmoid())
        self.pw_out = nn.Conv2d(c, c, 1)

        self.norm2 = FastLN2d(c)
        self.ffn_in = nn.Conv2d(c, c * 2, 1)
        self.ffn_out = nn.Conv2d(c, c, 1)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, log_gain_s: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(log_gain_s).chunk(2, dim=1)
        xn = self.norm1(x) * (1.0 + gamma) + beta
        p = self.pw_in(xn)
        y = self.sg(self.h_dw(p) + self.v_dw(p))

        ah = self.pool_h_conv(y.mean(dim=3, keepdim=True))  # (B, C, H, 1)
        aw = self.pool_w_conv(y.mean(dim=2, keepdim=True))  # (B, C, 1, W)
        y = y * self.strip_gate(ah + aw)

        y = x + self.drop_path(self.pw_out(y) * self.beta)
        z = self.sg(self.ffn_in(self.norm2(y)))
        return y + self.drop_path(self.ffn_out(z) * self.gamma)


class SeaSliceNeuralLUT(nn.Module):
    """v8: Physics-Guided Spatial-Varying 3D Color LUT + Anisotropic Strip-Attention (<= 300K)."""

    def __init__(self, c: int = 32, c_ref: int = 28, drop_path: float = 0.05):
        super().__init__()
        self.mode = "seaslice"
        self.register_buffer("tt_offset", torch.zeros(9))
        self.physics = PhysicsFrontEnd(c=c, grid_size=32, grid_depth=12, low_res=256)
        self.lut = Spatial3DLUT(m_luts=8, dim=13, c_water=c)

        c0, c1, c2 = c_ref, (c_ref * 3) // 2, c_ref * 2  # [28, 42, 56]
        # Refiner receives [J_lut, J_base, img, log_gain] = 12 ch
        self.intro = nn.Conv2d(12, c0, 3, 1, 1)
        self.enc0 = nn.ModuleList([GainNAFBlock(c0, dw_k=3, drop_path=0.0) for _ in range(2)])
        self.down01 = nn.Conv2d(c0, c1, 2, stride=2)

        self.enc1 = StripAttnBlock(c1, strip_k=13, drop_path=drop_path * 0.5)
        self.down12 = nn.Conv2d(c1, c2, 2, stride=2)

        self.ctx_proj = nn.Conv2d(c, c2, 1)
        self.mid_blocks = nn.ModuleList([
            StripAttnBlock(c2, strip_k=15, drop_path=drop_path),
            GainNAFBlock(c2, dw_k=5, drop_path=drop_path),
            StripAttnBlock(c2, strip_k=15, drop_path=drop_path),
            GainNAFBlock(c2, dw_k=5, drop_path=drop_path),
        ])

        self.up21 = nn.Sequential(nn.Conv2d(c2, c1 * 4, 1), nn.PixelShuffle(2))
        self.fuse1 = nn.Conv2d(c1 * 2, c1, 1)
        self.dec1 = StripAttnBlock(c1, strip_k=13, drop_path=drop_path * 0.5)

        self.up10 = nn.Sequential(nn.Conv2d(c1, c0 * 4, 1), nn.PixelShuffle(2))
        self.fuse0 = nn.Conv2d(c0 * 2, c0, 1)
        self.dec0 = nn.ModuleList([GainNAFBlock(c0, dw_k=3, drop_path=0.0) for _ in range(2)])

        self.outro = nn.Conv2d(c0, 3, 3, 1, 1)
        nn.init.zeros_(self.outro.weight)
        nn.init.zeros_(self.outro.bias)

    def forward(self, img: torch.Tensor):
        j_base, log_gain, water_feat, water_vec, aux = self.physics(img, self.tt_offset)
        j_lut = self.lut(j_base, aux["z"], water_feat, water_vec)
        aux["j_lut"] = j_lut
        if self.training:
            aux["reg_loss"] = 1e-3 * self.lut.tv_loss()

        ref_pad, orig_h, orig_w = _pad_to_mult(torch.cat([j_lut, j_base, img, log_gain], dim=1), mult=4)
        lg0, _, _ = _pad_to_mult(log_gain, mult=4)
        lg1 = F.avg_pool2d(lg0, 2, 2)
        lg2 = F.avg_pool2d(lg1, 2, 2)

        x0 = self.intro(ref_pad)
        for blk in self.enc0:
            x0 = blk(x0, lg0)

        x1 = self.enc1(self.down01(x0), lg1)
        x2 = self.down12(x1)
        x2 = x2 + self.ctx_proj(F.interpolate(water_feat, size=x2.shape[-2:], mode="bilinear", align_corners=False))
        x2 = self.mid_blocks[0](x2, lg2)
        x2 = self.mid_blocks[1](x2, lg2)
        x2 = self.mid_blocks[2](x2, lg2)
        x2 = self.mid_blocks[3](x2, lg2)

        y1 = self.dec1(self.fuse1(torch.cat([self.up21(x2), x1], dim=1)), lg1)
        y0 = self.fuse0(torch.cat([self.up10(y1), x0], dim=1))
        for blk in self.dec0:
            y0 = blk(y0, lg0)

        j_raw = j_lut + self.outro(y0)[:, :, :orig_h, :orig_w]
        aux["j_raw"] = j_raw
        out = j_raw if self.training else j_raw.clamp(0.0, 1.0)
        return out, aux


# ==============================================================================
# Synthesis (v9): Physics + Spatial 3D LUT + 3-Level Haar Wavelet + Strip + MDTA
# ==============================================================================

class SeaSliceOmni(nn.Module):
    """
    v9: Unified <=300K synthesis of our top exploratory principles:
      - Stage-1 Beer-Lambert PhysicsFrontEnd + Spatial-Varying 3D Color LUT (m_luts=6, dim=11)
      - 3-Level Lossless 2D Haar Wavelet Pyramid (H -> H/2 -> H/4 -> H/8) + Opponent color I/O
      - Lean full-res path (1+1 GainNAF at c0=20) for higher batch speed & 1080p throughput
      - DirectionalHFBlock at H/2 + StripAttnBlock at H/2 & H/4 + H/8 CrossCovMDTA bottleneck
    """

    def __init__(
        self,
        c: int = 32,
        c0: int = 20,
        c1: int = 36,
        c2: int = 48,
        c3: int = 52,
        drop_path: float = 0.05,
    ):
        super().__init__()
        self.mode = "seaslice"
        self.register_buffer("tt_offset", torch.zeros(9))
        self.physics = PhysicsFrontEnd(c=c, grid_size=32, grid_depth=12, low_res=256)
        self.lut = Spatial3DLUT(m_luts=6, dim=11, c_water=c)

        # Level 0 (H): [j_lut, j_base, img, Opp(j_lut), Opp(img), log_gain] = 18 ch
        self.intro = nn.Conv2d(18, c0, 3, 1, 1)
        self.enc0 = GainNAFBlock(c0, dw_k=3, drop_path=0.0)

        # Level 1 (H/2): Haar DWT -> LL1 (StripAttn) + HF1 (DirectionalHF)
        self.ll1_proj = nn.Conv2d(c0, c1, 1)
        self.hf1_proj = nn.Conv2d(3 * c0, 3 * c1, 1)
        self.enc1_ll = StripAttnBlock(c1, strip_k=13, drop_path=drop_path * 0.4)
        self.hf1_enc = DirectionalHFBlock(c1)

        # Level 2 (H/4): Haar DWT(LL1) -> StripAttn
        self.ll2_proj = nn.Conv2d(4 * c1, c2, 1)
        self.enc2 = StripAttnBlock(c2, strip_k=15, drop_path=drop_path * 0.7)

        # Level 3 (H/8): Haar DWT(x2) + water context -> CrossCovMDTA + GainNAF bottleneck
        self.ll3_proj = nn.Conv2d(4 * c2, c3, 1)
        self.ctx_proj = nn.Conv2d(c, c3, 1)
        self.mid_blocks = nn.ModuleList([
            CrossCovMDTABlock(c3, num_heads=4, drop_path=drop_path),
            GainNAFBlock(c3, dw_k=5, drop_path=drop_path),
            CrossCovMDTABlock(c3, num_heads=4, drop_path=drop_path),
            GainNAFBlock(c3, dw_k=5, drop_path=drop_path),
        ])

        # Up Level 3 -> Level 2 -> Level 1 -> Level 0 via exact IDWT
        self.ll3_to_sub = nn.Conv2d(c3, 4 * c2, 1)
        self.dec2 = StripAttnBlock(c2, strip_k=15, drop_path=drop_path * 0.7)

        self.ll2_to_sub = nn.Conv2d(c2, 4 * c1, 1)
        self.dec1_ll = StripAttnBlock(c1, strip_k=13, drop_path=drop_path * 0.4)
        self.hf1_dec = DirectionalHFBlock(c1)

        self.ll1_unproj = nn.Conv2d(c1, c0, 1)
        self.hf1_unproj = nn.Conv2d(3 * c1, 3 * c0, 1)
        self.dec0 = GainNAFBlock(c0, dw_k=3, drop_path=0.0)

        self.out_rgb = nn.Conv2d(c0, 3, 3, 1, 1)
        self.out_opp = nn.Conv2d(c0, 3, 1)
        nn.init.zeros_(self.out_rgb.weight)
        nn.init.zeros_(self.out_rgb.bias)
        nn.init.zeros_(self.out_opp.weight)
        nn.init.zeros_(self.out_opp.bias)

    def forward(self, img: torch.Tensor):
        j_base, log_gain, water_feat, water_vec, aux = self.physics(img, self.tt_offset)
        j_lut = self.lut(j_base, aux["z"], water_feat, water_vec)
        aux["j_lut"] = j_lut
        if self.training:
            aux["reg_loss"] = 1e-3 * self.lut.tv_loss()

        opp_lut = rgb_to_opponent(j_lut)
        opp_img = rgb_to_opponent(img)
        ref_in = torch.cat([j_lut, j_base, img, opp_lut, opp_img, log_gain], dim=1)
        ref_pad, orig_h, orig_w = _pad_to_mult(ref_in, mult=8)
        lg0, _, _ = _pad_to_mult(log_gain, mult=8)
        lg1 = F.avg_pool2d(lg0, 2, 2)
        lg2 = F.avg_pool2d(lg1, 2, 2)
        lg3 = F.avg_pool2d(lg2, 2, 2)

        x0 = self.enc0(self.intro(ref_pad), lg0)

        # Level 1 (H/2)
        ll1, lh1, hl1, hh1 = haar_dwt(x0)
        ll1 = self.enc1_ll(self.ll1_proj(ll1), lg1)
        hf1 = self.hf1_enc(self.hf1_proj(torch.cat([lh1, hl1, hh1], dim=1)), ll1)

        # Level 2 (H/4)
        ll2, lh2, hl2, hh2 = haar_dwt(ll1)
        x2 = self.enc2(self.ll2_proj(torch.cat([ll2, lh2, hl2, hh2], dim=1)), lg2)

        # Level 3 (H/8)
        ll3, lh3, hl3, hh3 = haar_dwt(x2)
        x3 = self.ll3_proj(torch.cat([ll3, lh3, hl3, hh3], dim=1))
        x3 = x3 + self.ctx_proj(F.interpolate(water_feat, size=x3.shape[-2:], mode="bilinear", align_corners=False))
        x3 = self.mid_blocks[0](x3)
        x3 = self.mid_blocks[1](x3, lg3)
        x3 = self.mid_blocks[2](x3)
        x3 = self.mid_blocks[3](x3, lg3)

        # IDWT Level 3 -> Level 2
        dll3, dlh3, dhl3, dhh3 = self.ll3_to_sub(x3).chunk(4, dim=1)
        y2 = self.dec2(x2 + haar_idwt(ll3 + dll3, lh3 + dlh3, hl3 + dhl3, hh3 + dhh3), lg2)

        # IDWT Level 2 -> Level 1
        dll2, dlh2, dhl2, dhh2 = self.ll2_to_sub(y2).chunk(4, dim=1)
        y_ll1 = self.dec1_ll(ll1 + haar_idwt(ll2 + dll2, lh2 + dlh2, hl2 + dhl2, hh2 + dhh2), lg1)
        y_hf1 = self.hf1_dec(hf1, y_ll1)

        # IDWT Level 1 -> Level 0
        rec_ll1 = self.ll1_unproj(y_ll1)
        rec_lh1, rec_hl1, rec_hh1 = self.hf1_unproj(y_hf1).chunk(3, dim=1)
        y0 = self.dec0(x0 + haar_idwt(rec_ll1, rec_lh1, rec_hl1, rec_hh1), lg0)

        res_rgb = self.out_rgb(y0)[:, :, :orig_h, :orig_w]
        res_opp = opponent_to_rgb(self.out_opp(y0)[:, :, :orig_h, :orig_w])
        j_raw = j_lut + res_rgb + res_opp
        aux["j_raw"] = j_raw
        out = j_raw if self.training else j_raw.clamp(0.0, 1.0)
        return out, aux


# ==============================================================================
# Paradigm 4 (v10): Lossless Unshuffle(2) + 2-Level Haar + T=3 Recurrent State
# ==============================================================================

class SeaSliceRecurrent(nn.Module):
    """
    v10: Zero full-res Stage-2 conv overhead via lossless PixelUnshuffle(2) (H -> H/2),
    2-level Haar DWT (H/2 -> H/4 -> H/8), wider feature channels, and T=3 weight-shared
    recurrent refinement iterations with persistent hidden state h1 and step FiLM.
    """

    def __init__(
        self,
        c: int = 32,
        c1: int = 44,
        c2: int = 56,
        c3: int = 72,
        n_steps: int = 3,
        drop_path: float = 0.05,
    ):
        super().__init__()
        self.mode = "seaslice"
        self.n_steps = max(1, int(n_steps))
        self.register_buffer("tt_offset", torch.zeros(9))
        self.physics = PhysicsFrontEnd(c=c, grid_size=32, grid_depth=12, low_res=256)

        # Input at H: [j_cur(3), img(3), Opp(j_cur)(3), log_gain(3)] = 12 ch -> unshuffle(2) = 48 ch at H/2
        self.intro = nn.Conv2d(48, c1, 3, 1, 1)
        self.step_fuse = nn.Conv2d(c1 * 2, c1, 1)
        with torch.no_grad():
            self.step_fuse.weight.zero_()
            self.step_fuse.weight[:c1, :c1, 0, 0].copy_(torch.eye(c1))
            self.step_fuse.bias.zero_()
        self.step_scale = nn.Parameter(torch.ones(self.n_steps, c1, 1, 1))
        with torch.no_grad():
            self.step_scale[1:].fill_(0.35)
        self.step_shift = nn.Parameter(torch.zeros(self.n_steps, c1, 1, 1))

        # Scale 1 (H/2): GainNAF + StripAttn
        self.enc1_naf = GainNAFBlock(c1, dw_k=5, drop_path=0.0)
        self.enc1_strip = StripAttnBlock(c1, strip_k=13, drop_path=drop_path * 0.4)

        # Scale 2 (H/4): Haar DWT -> StripAttn
        self.ll2_proj = nn.Conv2d(4 * c1, c2, 1)
        self.enc2 = StripAttnBlock(c2, strip_k=15, drop_path=drop_path * 0.7)

        # Scale 3 (H/8): Haar DWT -> water context + CrossCovMDTA + GainNAF
        self.ll3_proj = nn.Conv2d(4 * c2, c3, 1)
        self.ctx_proj = nn.Conv2d(c, c3, 1)
        self.mid_mdta = CrossCovMDTABlock(c3, num_heads=4, drop_path=drop_path)
        self.mid_naf = GainNAFBlock(c3, dw_k=5, drop_path=drop_path)

        # Decoder H/8 -> H/4 -> H/2
        self.ll3_to_sub = nn.Conv2d(c3, 4 * c2, 1)
        self.dec2 = GainNAFBlock(c2, dw_k=5, drop_path=drop_path * 0.7)

        self.ll2_to_sub = nn.Conv2d(c2, 4 * c1, 1)
        self.dec1 = GainNAFBlock(c1, dw_k=5, drop_path=drop_path * 0.4)

        # Full-res reconstruction via PixelShuffle(2)
        self.out_head = nn.Conv2d(c1, 12, 3, 1, 1)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def _run_step(
        self,
        j_cur: torch.Tensor,
        img: torch.Tensor,
        log_gain: torch.Tensor,
        water_feat: torch.Tensor,
        lg1: torch.Tensor,
        lg2: torch.Tensor,
        lg3: torch.Tensor,
        orig_h: int,
        orig_w: int,
        step_idx: int,
        h1: torch.Tensor = None,
    ):
        ref_in = torch.cat([j_cur, img, rgb_to_opponent(j_cur), log_gain], dim=1)
        ref_pad, _, _ = _pad_to_mult(ref_in, mult=8)
        u1 = F.pixel_unshuffle(ref_pad, 2)
        x1 = self.intro(u1)
        if h1 is not None:
            x1 = self.step_fuse(torch.cat([x1, h1], dim=1))
        x1 = x1 * self.step_scale[step_idx] + self.step_shift[step_idx]

        x1 = self.enc1_strip(self.enc1_naf(x1, lg1), lg1)

        ll2, lh2, hl2, hh2 = haar_dwt(x1)
        x2 = self.enc2(self.ll2_proj(torch.cat([ll2, lh2, hl2, hh2], dim=1)), lg2)

        ll3, lh3, hl3, hh3 = haar_dwt(x2)
        x3 = self.ll3_proj(torch.cat([ll3, lh3, hl3, hh3], dim=1))
        x3 = x3 + self.ctx_proj(F.interpolate(water_feat, size=x3.shape[-2:], mode="bilinear", align_corners=False))
        x3 = self.mid_naf(self.mid_mdta(x3), lg3)

        dll3, dlh3, dhl3, dhh3 = self.ll3_to_sub(x3).chunk(4, dim=1)
        y2 = self.dec2(x2 + haar_idwt(ll3 + dll3, lh3 + dlh3, hl3 + dhl3, hh3 + dhh3), lg2)

        dll2, dlh2, dhl2, dhh2 = self.ll2_to_sub(y2).chunk(4, dim=1)
        y1 = self.dec1(x1 + haar_idwt(ll2 + dll2, lh2 + dlh2, hl2 + dhl2, hh2 + dhh2), lg1)

        res = F.pixel_shuffle(self.out_head(y1), 2)[:, :, :orig_h, :orig_w]
        return j_cur + res, y1

    def forward(self, img: torch.Tensor):
        j_base, log_gain, water_feat, _, aux = self.physics(img, self.tt_offset)
        _, _, orig_h, orig_w = img.shape
        lg0, _, _ = _pad_to_mult(log_gain, mult=8)
        lg1 = F.avg_pool2d(lg0, 2, 2)
        lg2 = F.avg_pool2d(lg1, 2, 2)
        lg3 = F.avg_pool2d(lg2, 2, 2)

        j_cur = j_base
        h1 = None
        j_steps = []
        for s in range(self.n_steps):
            j_cur, h1 = self._run_step(
                j_cur, img, log_gain, water_feat, lg1, lg2, lg3, orig_h, orig_w, s, h1
            )
            j_steps.append(j_cur)

        aux["j_steps"] = j_steps
        aux["j_raw"] = j_cur
        out = j_cur if self.training else j_cur.clamp(0.0, 1.0)
        return out, aux


# ==============================================================================
# Paradigm 5 (v11): Exact Optical Tangent Null-Space Projection + Anti-Grid Polish
# ==============================================================================

def _local_highpass(img: torch.Tensor, scale: int = 16) -> torch.Tensor:
    """Resolution-consistent zero-mean local high-pass edges invariant to global water color."""
    _, _, h, w = img.shape
    lh = max(1, h // scale)
    lw = max(1, w // scale)
    low = F.adaptive_avg_pool2d(img, (lh, lw))
    return img - F.interpolate(low, size=(h, w), mode="bilinear", align_corners=False)


class OrthoPhysProjector(nn.Module):
    """
    Parameter-free orthogonal projection onto the complement of the per-channel
    4-mode revised-UIFM (Sea-thru) first-order optical tangent subspace span{u0, u1, u2, u3}.
    Prevents Stage-2 from drifting or hijacking Stage-1 global optical physics (9 scalars).
    """

    def __init__(self, ridge: float = 1e-3):
        super().__init__()
        self.ridge = float(ridge)

    def _build_basis(self, aux: dict):
        with torch.amp.autocast("cuda", enabled=False):
            z = aux["z"].float().detach()
            t = aux["T"].float().detach().clamp(min=0.10)
            bb = aux["beta_b"].float().detach()[:, :, None, None]
            jp = aux["j_phys"].float().detach()
            gate = aux.get("gate", 1.0)
            if torch.is_tensor(gate):
                gate = gate.float().detach()

            inv_t = 1.0 / t
            exp_bbz = torch.exp((-bb * z).clamp(min=-20.0, max=0.0))

            u1 = (gate * (1.0 - exp_bbz) * inv_t).clamp(-10.0, 10.0)
            u2 = (gate * z * exp_bbz * inv_t).clamp(-10.0, 10.0)
            u3 = (gate * z * jp).clamp(-10.0, 10.0)

            u1 = u1 / torch.sqrt(u1.pow(2).mean(dim=(-2, -1), keepdim=True) + 1e-6)
            u2 = u2 / torch.sqrt(u2.pow(2).mean(dim=(-2, -1), keepdim=True) + 1e-6)
            u3 = u3 / torch.sqrt(u3.pow(2).mean(dim=(-2, -1), keepdim=True) + 1e-6)
        return u1, u2, u3

    @torch.no_grad()
    def prepare(self, aux: dict):
        """Compute normalized tangent modes and symmetric (B, 3, 4, 4) Gram matrix without stacking."""
        with torch.amp.autocast("cuda", enabled=False):
            u1, u2, u3 = self._build_basis(aux)
            b, c, _, _ = u1.shape
            gram = u1.new_zeros((b, c, 4, 4))
            modes = (u1, u2, u3)
            gram[:, :, 0, 0] = 1.0 + self.ridge
            for k, uk in enumerate(modes, start=1):
                m0k = uk.mean(dim=(-2, -1))
                gram[:, :, 0, k] = m0k
                gram[:, :, k, 0] = m0k
                gram[:, :, k, k] = (uk * uk).mean(dim=(-2, -1)) + self.ridge
            for i in range(3):
                for j in range(i + 1, 3):
                    mij = (modes[i] * modes[j]).mean(dim=(-2, -1))
                    gram[:, :, i + 1, j + 1] = mij
                    gram[:, :, j + 1, i + 1] = mij
        return (u1, u2, u3, gram)

    def _solve_coeffs(self, r: torch.Tensor, state):
        u1, u2, u3, gram = state
        rhs = torch.stack(
            [
                r.mean(dim=(-2, -1)),
                (u1 * r).mean(dim=(-2, -1)),
                (u2 * r).mean(dim=(-2, -1)),
                (u3 * r).mean(dim=(-2, -1)),
            ],
            dim=-1,
        )
        return torch.linalg.solve(gram, rhs.unsqueeze(-1)).squeeze(-1)

    def parallel_component(self, res: torch.Tensor, aux_or_state) -> torch.Tensor:
        """Return optical-tangent component Pi_parallel(res) in float32."""
        state = self.prepare(aux_or_state) if isinstance(aux_or_state, dict) else aux_or_state
        u1, u2, u3, _ = state
        with torch.amp.autocast("cuda", enabled=False):
            r = res.float()
            coeff = self._solve_coeffs(r, state)
            c0 = coeff[:, :, 0:1, None]
            c1 = coeff[:, :, 1:2, None]
            c2 = coeff[:, :, 2:3, None]
            c3 = coeff[:, :, 3:4, None]
            return c0 + c1 * u1 + c2 * u2 + c3 * u3

    def project(self, res: torch.Tensor, state) -> torch.Tensor:
        """Differentiable orthogonal projection Pi_perp(res) preserving input dtype."""
        u1, u2, u3, _ = state
        orig_dtype = res.dtype
        with torch.amp.autocast("cuda", enabled=False):
            r = res.float()
            coeff = self._solve_coeffs(r, state)
            c0 = coeff[:, :, 0:1, None]
            c1 = coeff[:, :, 1:2, None]
            c2 = coeff[:, :, 2:3, None]
            c3 = coeff[:, :, 3:4, None]
            out = r - c0 - c1 * u1 - c2 * u2 - c3 * u3
        return out.to(orig_dtype)

    def forward(self, res: torch.Tensor, aux: dict) -> torch.Tensor:
        return self.project(res, self.prepare(aux))

    @torch.no_grad()
    def optical_energy_ratio(self, res: torch.Tensor, aux_or_state) -> float:
        """Fraction of residual energy lying inside the Stage-1 optical tangent subspace."""
        with torch.amp.autocast("cuda", enabled=False):
            r = res.float()
            par = self.parallel_component(r, aux_or_state)
            ratio = par.pow(2).sum() / (r.pow(2).sum() + 1e-12)
        return float(ratio.item())


class AntiGridPolish(nn.Module):
    """Lightweight (~721 params) full-res 3x3 polish eliminating PixelShuffle(2) micro-grid artifacts."""

    def __init__(self, c_p: int = 10):
        super().__init__()
        self.in_proj = nn.Conv2d(9, c_p, 1)
        self.dw = nn.Conv2d(c_p, c_p, 3, 1, 1, groups=c_p)
        self.film = nn.Conv2d(3, 2 * c_p, 1)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.pw = nn.Conv2d(c_p, c_p, 1)
        self.out = nn.Conv2d(c_p, 3, 3, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, res: torch.Tensor, img_hp: torch.Tensor, log_gain: torch.Tensor) -> torch.Tensor:
        h = self.dw(self.in_proj(torch.cat([res, img_hp, log_gain], dim=1)))
        gamma, beta = self.film(log_gain).chunk(2, dim=1)
        h = self.pw(F.gelu(h * (1.0 + gamma) + beta))
        return res + self.out(h)


class SeaSliceOrthoPhys(nn.Module):
    """
    v11: Recurrent PixelUnshuffle(2) Haar-UNet constrained strictly to the orthogonal complement
    of the Stage-1 revised-UIFM optical tangent subspace, with raw high-pass edge injection
    and a single post-loop AntiGridPolish layer preserving 4K fp16 non-OOM execution.
    """

    def __init__(
        self,
        c: int = 32,
        c1: int = 44,
        c2: int = 56,
        c3: int = 72,
        n_steps: int = 3,
        drop_path: float = 0.05,
        use_ortho: bool = True,
        hp_raw: bool = True,
        polish_ch: int = 10,
        ortho_ridge: float = 1e-3,
    ):
        super().__init__()
        self.mode = "seaslice"
        self.n_steps = max(1, int(n_steps))
        self.ortho_phys = bool(use_ortho)
        self.hp_raw = bool(hp_raw)
        self.register_buffer("tt_offset", torch.zeros(9))
        self.physics = PhysicsFrontEnd(c=c, grid_size=32, grid_depth=12, low_res=256)
        self.ortho = OrthoPhysProjector(ridge=ortho_ridge)

        # Input at H: [j_cur(3), raw_edge(3), Opp(j_cur)(3), log_gain(3)] = 12 ch -> unshuffle(2) = 48 ch
        self.intro = nn.Conv2d(48, c1, 3, 1, 1)
        self.step_fuse = nn.Conv2d(c1 * 2, c1, 1)
        with torch.no_grad():
            self.step_fuse.weight.zero_()
            self.step_fuse.weight[:c1, :c1, 0, 0].copy_(torch.eye(c1))
            self.step_fuse.bias.zero_()
        self.step_scale = nn.Parameter(torch.ones(self.n_steps, c1, 1, 1))
        with torch.no_grad():
            self.step_scale[1:].fill_(0.35)
        self.step_shift = nn.Parameter(torch.zeros(self.n_steps, c1, 1, 1))

        # Scale 1 (H/2): GainNAF + StripAttn
        self.enc1_naf = GainNAFBlock(c1, dw_k=5, drop_path=0.0)
        self.enc1_strip = StripAttnBlock(c1, strip_k=13, drop_path=drop_path * 0.4)

        # Scale 2 (H/4): Haar DWT -> StripAttn
        self.ll2_proj = nn.Conv2d(4 * c1, c2, 1)
        self.enc2 = StripAttnBlock(c2, strip_k=15, drop_path=drop_path * 0.7)

        # Scale 3 (H/8): Haar DWT -> water context + CrossCovMDTA + GainNAF
        self.ll3_proj = nn.Conv2d(4 * c2, c3, 1)
        self.ctx_proj = nn.Conv2d(c, c3, 1)
        self.mid_mdta = CrossCovMDTABlock(c3, num_heads=4, drop_path=drop_path)
        self.mid_naf = GainNAFBlock(c3, dw_k=5, drop_path=drop_path)

        # Decoder H/8 -> H/4 -> H/2
        self.ll3_to_sub = nn.Conv2d(c3, 4 * c2, 1)
        self.dec2 = GainNAFBlock(c2, dw_k=5, drop_path=drop_path * 0.7)

        self.ll2_to_sub = nn.Conv2d(c2, 4 * c1, 1)
        self.dec1 = GainNAFBlock(c1, dw_k=5, drop_path=drop_path * 0.4)

        # Full-res delta reconstruction + single post-loop polish
        self.out_head = nn.Conv2d(c1, 12, 3, 1, 1)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)
        self.polish = AntiGridPolish(c_p=polish_ch)

    def _run_step(
        self,
        j_cur: torch.Tensor,
        raw_edge: torch.Tensor,
        log_gain: torch.Tensor,
        water_feat: torch.Tensor,
        lg1: torch.Tensor,
        lg2: torch.Tensor,
        lg3: torch.Tensor,
        orig_h: int,
        orig_w: int,
        step_idx: int,
        h1: torch.Tensor = None,
    ):
        ref_in = torch.cat([j_cur, raw_edge, rgb_to_opponent(j_cur), log_gain], dim=1)
        ref_pad, _, _ = _pad_to_mult(ref_in, mult=8)
        u1 = F.pixel_unshuffle(ref_pad, 2)
        x1 = self.intro(u1)
        if h1 is not None:
            x1 = self.step_fuse(torch.cat([x1, h1], dim=1))
        x1 = x1 * self.step_scale[step_idx] + self.step_shift[step_idx]

        x1 = self.enc1_strip(self.enc1_naf(x1, lg1), lg1)

        ll2, lh2, hl2, hh2 = haar_dwt(x1)
        x2 = self.enc2(self.ll2_proj(torch.cat([ll2, lh2, hl2, hh2], dim=1)), lg2)

        ll3, lh3, hl3, hh3 = haar_dwt(x2)
        x3 = self.ll3_proj(torch.cat([ll3, lh3, hl3, hh3], dim=1))
        x3 = x3 + self.ctx_proj(F.interpolate(water_feat, size=x3.shape[-2:], mode="bilinear", align_corners=False))
        x3 = self.mid_naf(self.mid_mdta(x3), lg3)

        dll3, dlh3, dhl3, dhh3 = self.ll3_to_sub(x3).chunk(4, dim=1)
        y2 = self.dec2(x2 + haar_idwt(ll3 + dll3, lh3 + dlh3, hl3 + dhl3, hh3 + dhh3), lg2)

        dll2, dlh2, dhl2, dhh2 = self.ll2_to_sub(y2).chunk(4, dim=1)
        y1 = self.dec1(x1 + haar_idwt(ll2 + dll2, lh2 + dlh2, hl2 + dhl2, hh2 + dhh2), lg1)

        d_res = F.pixel_shuffle(self.out_head(y1), 2)[:, :, :orig_h, :orig_w]
        return d_res, y1

    def forward(self, img: torch.Tensor):
        j_base, log_gain, water_feat, _, aux = self.physics(img, self.tt_offset)
        _, _, orig_h, orig_w = img.shape
        lg0, _, _ = _pad_to_mult(log_gain, mult=8)
        lg1 = F.avg_pool2d(lg0, 2, 2)
        lg2 = F.avg_pool2d(lg1, 2, 2)
        lg3 = F.avg_pool2d(lg2, 2, 2)

        img_hp = _local_highpass(img, scale=16)
        raw_edge = img_hp if self.hp_raw else img

        if self.ortho_phys and (not self.training) and bool((self.tt_offset != 0).any().item()):
            with torch.no_grad():
                _, _, _, _, aux_basis = self.physics(img, self.tt_offset.new_zeros(9))
        else:
            aux_basis = aux

        cache_ortho = self.ortho_phys and (orig_h * orig_w <= 1_048_576)
        proj_state = self.ortho.prepare(aux_basis) if cache_ortho else None

        res_acc = torch.zeros_like(j_base)
        j_cur = j_base
        h1 = None
        j_steps = []
        for s in range(self.n_steps):
            d_res, h1 = self._run_step(
                j_cur, raw_edge, log_gain, water_feat, lg1, lg2, lg3, orig_h, orig_w, s, h1
            )
            res_acc = res_acc + d_res
            if self.ortho_phys:
                res_acc = self.ortho.project(res_acc, proj_state) if proj_state is not None else self.ortho(res_acc, aux_basis)
            j_cur = j_base + res_acc
            j_steps.append(j_cur)

        res_final = self.polish(res_acc, img_hp, log_gain)
        if self.ortho_phys:
            res_final = self.ortho.project(res_final, proj_state) if proj_state is not None else self.ortho(res_final, aux_basis)
        j_out = j_base + res_final
        j_steps[-1] = j_out

        aux["j_steps"] = j_steps
        aux["j_raw"] = j_out
        aux["res_ortho"] = res_final
        aux["preserve_phys_sup"] = True
        out = j_out if self.training else j_out.clamp(0.0, 1.0)
        return out, aux


# ==============================================================================
# Paradigm 6 (v12): Closed-Loop Parameter/Grid Feedback + Optical Tangent Null-Space
# ==============================================================================

def _extract_seathru_stats(x_low: torch.Tensor, z_low: torch.Tensor) -> torch.Tensor:
    """
    Extract 57 differentiable global + 4-stratum range-binned Sea-thru image statistics
    at 32x32 resolution (in float32, invariant to image scale).
    """
    with torch.amp.autocast("cuda", enabled=False):
        x32 = F.adaptive_avg_pool2d(x_low.float(), (32, 32))
        z32 = F.adaptive_avg_pool2d(z_low.float(), (32, 32))
        b = x32.shape[0]
        x_flat = x32.flatten(2)  # (B, 3, 1024)

        g_mean = x_flat.mean(dim=-1)
        g_std = torch.sqrt(x_flat.var(dim=-1, unbiased=False) + 1e-6)
        x_sorted, _ = torch.sort(x_flat, dim=-1)
        q_idx = torch.tensor([20, 102, 512, 922, 1003], device=x32.device, dtype=torch.long)
        g_quants = x_sorted.index_select(dim=-1, index=q_idx).flatten(1)  # (B, 15)

        idx = torch.argsort(z32.detach().flatten(1), dim=-1)  # (B, 1024)
        idx_c = idx[:, None, :].expand(-1, 3, -1)
        x_strata = torch.gather(x_flat, 2, idx_c).view(b, 3, 4, 256)
        s_sorted, _ = torch.sort(x_strata, dim=-1)
        s_mean = x_strata.mean(dim=-1)
        s_p5 = s_sorted[:, :, :, 12]
        s_p95 = s_sorted[:, :, :, 243]
        strata_36 = torch.cat([s_mean, s_p5, s_p95], dim=-1).flatten(1)  # (B, 36)

        stats = torch.cat([g_mean, g_std, g_quants, strata_36], dim=1)
    return stats.to(x_low.dtype)


class PhysicsFrontEndV2(nn.Module):
    """
    Strengthened Stage-1 Beer-Lambert + White-Balance estimator (~90K params, runs at 256x256).
    Incorporates CrossCovMDTA at 32x32 and 57 Sea-thru range-stratified image statistics
    to predict 15 global optical scalars (beta_D, beta_B, B_inf, s_wb, o_wb).
    """

    def __init__(
        self,
        c_s1: int = 48,
        grid_size: int = 32,
        grid_depth: int = 12,
        low_res: int = 256,
        t_min: float = 0.08,
        mlp_hid: int = 64,
    ):
        super().__init__()
        self.c_s1 = c_s1
        self.gh = self.gw = grid_size
        self.D = grid_depth
        self.low_res = low_res
        self.t_min = t_min

        self.stem = nn.Conv2d(3, 24, 3, 2, 1)
        self.b1 = DWBlock(24)
        self.d2 = Down(24, c_s1)
        self.b2 = DWBlock(c_s1)
        self.d3 = Down(c_s1, c_s1)
        self.b3 = DWBlock(c_s1)
        self.b4 = DWBlock(c_s1)
        self.mdta = CrossCovMDTABlock(c_s1, num_heads=4, ffn_expand=2, drop_path=0.0)
        self.pool_grid = nn.AdaptiveAvgPool2d((grid_size, grid_size)) if grid_size != low_res // 8 else nn.Identity()

        self.z_head = nn.Conv2d(c_s1, grid_depth, 1)
        nn.init.constant_(self.z_head.bias, -1.5)
        self.res_head = nn.Conv2d(c_s1, 3 * grid_depth, 1)
        nn.init.zeros_(self.res_head.weight)
        nn.init.zeros_(self.res_head.bias)

        self.glob = nn.Sequential(
            nn.Linear(3 * c_s1 + 57, mlp_hid),
            nn.GELU(),
            nn.Linear(mlp_hid, 15),
        )
        with torch.no_grad():
            self.glob[-1].bias.copy_(
                torch.tensor([-0.5, -1.0, -1.2, -0.5, -1.0, -1.2, -1.5, -0.5, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            )

        self.guide = nn.Sequential(
            nn.Conv2d(3, 3, 3, 1, 1, groups=3),
            nn.Conv2d(3, 12, 1),
            nn.GELU(),
            nn.Conv2d(12, 1, 1),
            nn.Sigmoid(),
        )

        self.blender = nn.Conv2d(9, 3, 1)
        nn.init.zeros_(self.blender.weight)
        nn.init.constant_(self.blender.bias, 1.0)

    def encode(self, img: torch.Tensor):
        x = F.interpolate(img, size=(self.low_res, self.low_res), mode="bilinear", align_corners=False)
        f = self.b1(self.stem(x))
        f = self.b2(self.d2(f))
        f = self.mdta(self.b4(self.b3(self.d3(f))))
        fg = self.pool_grid(f)
        b = img.shape[0]
        z_g = self.z_head(fg).view(b, 1, self.D, self.gh, self.gw)
        r_g = self.res_head(fg).view(b, 3, self.D, self.gh, self.gw)
        fused_grid = torch.cat([z_g, r_g], dim=1)

        z_low = F.softplus(z_g.mean(dim=2))  # (B, 1, gh, gw)
        f_mean = f.mean(dim=(2, 3))
        f_std = torch.sqrt(f.var(dim=(2, 3), unbiased=False) + 1e-6)
        f_max = f.amax(dim=(2, 3))
        stats = _extract_seathru_stats(x, z_low)
        p_init = self.glob(torch.cat([f_mean, f_std, f_max, stats], dim=1))
        guide = self.guide(img)
        return fused_grid, p_init, f, guide

    def invert_from_grid(
        self,
        img: torch.Tensor,
        fused_grid: torch.Tensor,
        guide: torch.Tensor,
        p15: torch.Tensor,
        tt_offset: torch.Tensor,
    ):
        sliced = slice_grid(fused_grid, guide)
        with torch.amp.autocast("cuda", enabled=False):
            img_f = img.float()
            p_phys = p15[:, :9].float() + tt_offset.float()
            beta_d = F.softplus(p_phys[:, 0:3]) + 1e-3
            beta_b = F.softplus(p_phys[:, 3:6]) + 1e-3
            b_inf = torch.sigmoid(p_phys[:, 6:9])
            w_wb = torch.exp(torch.tanh(p15[:, 9:12].float()) * 0.6)
            o_wb = torch.tanh(p15[:, 12:15].float()) * 0.15

            z = F.softplus(sliced[:, 0:1].float())
            delta = sliced[:, 1:4].float()
            bd = beta_d[:, :, None, None]
            bb = beta_b[:, :, None, None]
            binf = b_inf[:, :, None, None]

            log_t = -bd * z
            t = torch.exp((log_t + delta).clamp(max=0.0)).clamp(min=self.t_min, max=1.0)
            back = binf * (1.0 - torch.exp(-bb * z))
            j_phys_raw = ((img_f - back) / t).clamp(-0.25, 1.25)
            j_phys_c = j_phys_raw.clamp(0.0, 1.0)
            j_wb = (w_wb[:, :, None, None] * j_phys_raw + o_wb[:, :, None, None]).clamp(-0.25, 1.25)
            log_gain = -torch.log(t)

        j_phys_c_dt = j_phys_c.to(img.dtype)
        log_gain_dt = log_gain.to(img.dtype)
        alpha = torch.sigmoid(self.blender(torch.cat([j_phys_c_dt, img, log_gain_dt], dim=1)))
        j_base = (alpha.float() * j_wb + (1.0 - alpha.float()) * img_f).to(img.dtype)

        aux = {
            "guide": guide,
            "z": z,
            "T": t,
            "B": back,
            "delta": delta,
            "log_t": log_t,
            "beta_d": beta_d,
            "beta_b": beta_b,
            "b_inf": b_inf,
            "w_wb": w_wb,
            "o_wb": o_wb,
            "j_phys": j_phys_c_dt,
            "j_base": j_base,
            "gate": alpha,
        }
        return j_base, log_gain_dt, aux

    def forward(self, img: torch.Tensor, tt_offset: torch.Tensor):
        fused_grid, p_init, water_feat, guide = self.encode(img)
        j_base, log_gain, aux = self.invert_from_grid(img, fused_grid, guide, p_init, tt_offset)
        return j_base, log_gain, water_feat, p_init, aux


class SeaSliceClosedLoopOrtho(nn.Module):
    """
    v12: Closed-loop parameter/grid feedback + exact optical tangent null-space projection.
    Stage-2 feeds back global 15-scalar updates dp and 32x32 grid corrections dgrid into the
    physics inversion, while spatial pixel residuals remain strictly orthogonal to U_0.
    """

    def __init__(
        self,
        c_s1: int = 48,
        c1: int = 36,
        c2: int = 48,
        c3: int = 64,
        n_steps: int = 3,
        drop_path: float = 0.05,
        use_ortho: bool = True,
        polish_ch: int = 10,
        ortho_ridge: float = 1e-3,
        grid_size: int = 32,
        grid_depth: int = 12,
    ):
        super().__init__()
        self.mode = "seaslice"
        self.n_steps = max(1, int(n_steps))
        self.ortho_phys = bool(use_ortho)
        self.gh = self.gw = grid_size
        self.D = grid_depth
        self.register_buffer("tt_offset", torch.zeros(9))
        self.physics = PhysicsFrontEndV2(
            c_s1=c_s1, grid_size=grid_size, grid_depth=grid_depth, low_res=256
        )
        self.ortho = OrthoPhysProjector(ridge=ortho_ridge)

        # Input at H: [j_cur(3), img(3), Opp(j_cur)(3), log_gain(3)] = 12 ch -> unshuffle(2) = 48 ch at H/2
        self.intro = nn.Conv2d(48, c1, 3, 1, 1)
        self.step_fuse = nn.Conv2d(c1 * 2, c1, 1)
        with torch.no_grad():
            self.step_fuse.weight.zero_()
            self.step_fuse.weight[:c1, :c1, 0, 0].copy_(torch.eye(c1))
            self.step_fuse.bias.zero_()
        self.step_scale = nn.Parameter(torch.ones(self.n_steps, c1, 1, 1))
        with torch.no_grad():
            self.step_scale[1:].fill_(0.35)
        self.step_shift = nn.Parameter(torch.zeros(self.n_steps, c1, 1, 1))

        # Scale 1 (H/2): GainNAF + StripAttn
        self.enc1_naf = GainNAFBlock(c1, dw_k=5, drop_path=0.0)
        self.enc1_strip = StripAttnBlock(c1, strip_k=13, drop_path=drop_path * 0.4)

        # Scale 2 (H/4): Haar DWT -> StripAttn
        self.ll2_proj = nn.Conv2d(4 * c1, c2, 1)
        self.enc2 = StripAttnBlock(c2, strip_k=15, drop_path=drop_path * 0.7)

        # Scale 3 (H/8): Haar DWT -> water context + CrossCovMDTA + GainNAF
        self.ll3_proj = nn.Conv2d(4 * c2, c3, 1)
        self.ctx_proj = nn.Conv2d(c_s1, c3, 1)
        self.mid_mdta = CrossCovMDTABlock(c3, num_heads=4, drop_path=drop_path)
        self.mid_naf = GainNAFBlock(c3, dw_k=5, drop_path=drop_path)

        # Closed-loop parameter & bilateral-grid feedback heads
        self.theta_head = nn.Sequential(
            nn.Linear(3 * c3, 48),
            nn.GELU(),
            nn.Linear(48, 15),
        )
        nn.init.zeros_(self.theta_head[-1].weight)
        nn.init.zeros_(self.theta_head[-1].bias)

        self.grid_head = nn.Conv2d(c3, 4 * grid_depth, 1)
        nn.init.zeros_(self.grid_head.weight)
        nn.init.zeros_(self.grid_head.bias)

        # Decoder H/8 -> H/4 -> H/2
        self.ll3_to_sub = nn.Conv2d(c3, 4 * c2, 1)
        self.dec2 = GainNAFBlock(c2, dw_k=5, drop_path=drop_path * 0.7)

        self.ll2_to_sub = nn.Conv2d(c2, 4 * c1, 1)
        self.dec1 = GainNAFBlock(c1, dw_k=5, drop_path=drop_path * 0.4)

        # Full-res delta reconstruction + single post-loop polish
        self.out_head = nn.Conv2d(c1, 12, 3, 1, 1)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)
        self.polish = AntiGridPolish(c_p=polish_ch)

    def _run_step(
        self,
        j_cur: torch.Tensor,
        img: torch.Tensor,
        log_gain: torch.Tensor,
        water_feat: torch.Tensor,
        lg1: torch.Tensor,
        lg2: torch.Tensor,
        lg3: torch.Tensor,
        orig_h: int,
        orig_w: int,
        step_idx: int,
        h1: torch.Tensor = None,
    ):
        ref_in = torch.cat([j_cur, img, rgb_to_opponent(j_cur), log_gain], dim=1)
        ref_pad, _, _ = _pad_to_mult(ref_in, mult=8)
        u1 = F.pixel_unshuffle(ref_pad, 2)
        x1 = self.intro(u1)
        if h1 is not None:
            x1 = self.step_fuse(torch.cat([x1, h1], dim=1))
        x1 = x1 * self.step_scale[step_idx] + self.step_shift[step_idx]

        x1 = self.enc1_strip(self.enc1_naf(x1, lg1), lg1)

        ll2, lh2, hl2, hh2 = haar_dwt(x1)
        x2 = self.enc2(self.ll2_proj(torch.cat([ll2, lh2, hl2, hh2], dim=1)), lg2)

        ll3, lh3, hl3, hh3 = haar_dwt(x2)
        x3 = self.ll3_proj(torch.cat([ll3, lh3, hl3, hh3], dim=1))
        x3 = x3 + self.ctx_proj(F.interpolate(water_feat, size=x3.shape[-2:], mode="bilinear", align_corners=False))
        x3 = self.mid_naf(self.mid_mdta(x3), lg3)

        # Parameter and grid feedback signals from H/8 bottleneck
        x3_f = x3.float()
        x3_pool = torch.cat(
            [
                x3_f.mean(dim=(2, 3)),
                torch.sqrt(x3_f.var(dim=(2, 3), unbiased=False) + 1e-6),
                x3_f.amax(dim=(2, 3)),
            ],
            dim=1,
        ).to(x3.dtype)
        dp = 0.5 * torch.tanh(self.theta_head(x3_pool).float())
        x3_grid = F.adaptive_avg_pool2d(x3, (self.gh, self.gw))
        dgrid = 0.5 * torch.tanh(self.grid_head(x3_grid).float()).view(-1, 4, self.D, self.gh, self.gw)

        dll3, dlh3, dhl3, dhh3 = self.ll3_to_sub(x3).chunk(4, dim=1)
        y2 = self.dec2(x2 + haar_idwt(ll3 + dll3, lh3 + dlh3, hl3 + dhl3, hh3 + dhh3), lg2)

        dll2, dlh2, dhl2, dhh2 = self.ll2_to_sub(y2).chunk(4, dim=1)
        y1 = self.dec1(x1 + haar_idwt(ll2 + dll2, lh2 + dlh2, hl2 + dhl2, hh2 + dhh2), lg1)

        d_res = F.pixel_shuffle(self.out_head(y1), 2)[:, :, :orig_h, :orig_w]
        return d_res, y1, dp, dgrid

    def _run_closed_loop(self, img: torch.Tensor):
        grid_cur, p_cur, water_feat, guide = self.physics.encode(img)
        zero_off = self.tt_offset.new_zeros(9)
        j_base, log_gain, aux = self.physics.invert_from_grid(img, grid_cur, guide, p_cur, zero_off)
        _, _, orig_h, orig_w = img.shape

        res_acc = torch.zeros_like(j_base)
        j_cur = j_base
        h1 = None
        j_steps = []
        for s in range(self.n_steps):
            lg0, _, _ = _pad_to_mult(log_gain, mult=8)
            lg1 = F.avg_pool2d(lg0, 2, 2)
            lg2 = F.avg_pool2d(lg1, 2, 2)
            lg3 = F.avg_pool2d(lg2, 2, 2)

            d_res, h1, dp, dgrid = self._run_step(
                j_cur, img, log_gain, water_feat, lg1, lg2, lg3, orig_h, orig_w, s, h1
            )
            p_cur = p_cur + dp.to(p_cur.dtype)
            grid_cur = grid_cur + dgrid.to(grid_cur.dtype)
            j_base, log_gain, aux = self.physics.invert_from_grid(img, grid_cur, guide, p_cur, zero_off)

            res_acc = res_acc + d_res
            if self.ortho_phys:
                res_acc = self.ortho(res_acc, aux)
            j_cur = j_base + res_acc
            j_steps.append(j_cur)

        return grid_cur, guide, p_cur, j_base, log_gain, aux, res_acc, j_steps

    @torch.no_grad()
    def prepare_fast_tta(self, x: torch.Tensor):
        """Run the closed-loop network once at low resolution and freeze (grid*, guide*, p*)."""
        grid_star, guide_star, p_star, _, _, _, _, _ = self._run_closed_loop(x)
        return (grid_star.detach(), guide_star.detach(), p_star.detach())

    def invert_fast_tta(self, x: torch.Tensor, state, offset: torch.Tensor):
        """Zero-convolution Beer-Lambert + WB inversion from frozen closed-loop state."""
        grid_star, guide_star, p_star = state
        j_base, _, aux = self.physics.invert_from_grid(x, grid_star, guide_star, p_star, offset)
        return j_base, aux

    def forward(self, img: torch.Tensor):
        img_hp = _local_highpass(img, scale=16)

        use_tta_path = (not self.training) and (
            self.tt_offset.requires_grad or bool((self.tt_offset != 0).any().item())
        )
        if use_tta_path:
            with torch.no_grad():
                grid_star, guide_star, p_star, _, _, aux_0, res_acc_0, _ = self._run_closed_loop(img)
            j_base_cal, log_gain_cal, aux_cal = self.physics.invert_from_grid(
                img, grid_star, guide_star, p_star, self.tt_offset
            )
            res_cal = self.polish(res_acc_0, img_hp, log_gain_cal)
            if self.ortho_phys:
                res_cal = self.ortho(res_cal.float(), aux_0)
            res_f32 = res_cal.float()
            j_out_f32 = j_base_cal.float() + res_f32
            aux_cal["j_raw"] = j_out_f32
            aux_cal["res_ortho"] = res_f32
            return j_out_f32.clamp(0.0, 1.0).to(img.dtype), aux_cal

        _, _, p_cur, j_base, log_gain, aux, res_acc, j_steps = self._run_closed_loop(img)
        res_final = self.polish(res_acc, img_hp, log_gain)
        if self.ortho_phys:
            res_final = self.ortho(res_final.float(), aux)
        res_f32 = res_final.float()
        j_out_f32 = j_base.float() + res_f32
        j_steps[-1] = j_out_f32

        aux["j_steps"] = j_steps
        aux["j_raw"] = j_out_f32
        aux["res_ortho"] = res_f32
        aux["preserve_phys_sup"] = True
        aux["w_base_override"] = 0.35
        aux["reg_loss"] = 0.02 * (p_cur[:, 9:12].float().pow(2).mean() + p_cur[:, 12:15].float().pow(2).mean())
        out = j_out_f32.to(img.dtype) if self.training else j_out_f32.clamp(0.0, 1.0).to(img.dtype)
        return out, aux


class SeaSliceFastClosedLoopOrtho(nn.Module):
    """
    v13: Single-pass (T=1) closed-loop optical feedback with decoder re-conditioning
    and exact optical tangent null-space projection (<300K params, <6.25G FLOPs, <17.5ms).
    """

    def __init__(
        self,
        c_s1: int = 44,
        c0: int = 24,
        c1: int = 44,
        c2: int = 64,
        drop_path: float = 0.05,
        use_ortho: bool = True,
        ortho_ridge: float = 1e-5,
        grid_size: int = 32,
        grid_depth: int = 12,
    ):
        super().__init__()
        self.mode = "seaslice"
        self.ortho_phys = bool(use_ortho)
        self.gh = self.gw = grid_size
        self.D = grid_depth
        self.register_buffer("tt_offset", torch.zeros(9))
        self.physics = PhysicsFrontEndV2(
            c_s1=c_s1, grid_size=grid_size, grid_depth=grid_depth, low_res=256, mlp_hid=64
        )
        self.ortho = OrthoPhysProjector(ridge=ortho_ridge)

        # Stage-2 single-pass (T=1) full-res + multi-scale encoder-decoder
        self.intro = nn.Conv2d(12, c0, 3, 1, 1)
        self.enc0 = GainNAFBlock(c0, dw_k=3, drop_path=0.0)
        self.down01 = nn.Conv2d(c0, c1, 2, stride=2)
        self.enc1_naf = GainNAFBlock(c1, dw_k=5, drop_path=drop_path * 0.4)
        self.enc1_strip = StripAttnBlock(c1, strip_k=13, drop_path=drop_path * 0.4)
        self.down12 = nn.Conv2d(c1, c2, 2, stride=2)

        self.ctx_proj = nn.Conv2d(c_s1, c2, 1)
        self.mid_mdta = CrossCovMDTABlock(c2, num_heads=4, drop_path=drop_path)
        self.mid_naf = nn.ModuleList([GainNAFBlock(c2, dw_k=5, drop_path=drop_path) for _ in range(2)])

        # Closed-loop bottleneck heads (zero-init for smooth residual start)
        self.theta_head = nn.Sequential(nn.Linear(3 * c2, 48), nn.GELU(), nn.Linear(48, 15))
        nn.init.zeros_(self.theta_head[-1].weight)
        nn.init.zeros_(self.theta_head[-1].bias)
        self.grid_head = nn.Conv2d(c2, 4 * grid_depth, 1)
        nn.init.zeros_(self.grid_head.weight)
        nn.init.zeros_(self.grid_head.bias)

        # Decoder re-conditioned on updated optical log-gain and physics delta
        self.up21 = nn.Sequential(nn.Conv2d(c2, c1 * 4, 1), nn.PixelShuffle(2))
        self.fuse1 = nn.Conv2d(c1 * 2, c1, 1)
        self.dec1 = nn.ModuleList([GainNAFBlock(c1, dw_k=5, drop_path=drop_path * 0.5) for _ in range(2)])
        self.up10 = nn.Sequential(nn.Conv2d(c1, c0 * 4, 1), nn.PixelShuffle(2))
        self.fuse0 = nn.Conv2d(c0 * 2 + 3, c0, 1)
        self.dec0 = GainNAFBlock(c0, dw_k=3, drop_path=0.0)
        self.outro = nn.Conv2d(c0, 3, 3, 1, 1)
        nn.init.zeros_(self.outro.weight)
        nn.init.zeros_(self.outro.bias)

    def _run_backbone(self, img: torch.Tensor):
        grid0, p0, wf, guide = self.physics.encode(img)
        zero_off = self.tt_offset.new_zeros(9)
        j_base0, lg0_raw, _ = self.physics.invert_from_grid(img, grid0, guide, p0, zero_off)

        ref_in = torch.cat([j_base0, img, rgb_to_opponent(j_base0), lg0_raw], dim=1)
        ref_pad, orig_h, orig_w = _pad_to_mult(ref_in, mult=4)
        lg0, _, _ = _pad_to_mult(lg0_raw, mult=4)
        lg1 = F.avg_pool2d(lg0, 2, 2)
        lg2 = F.avg_pool2d(lg1, 2, 2)

        x0 = self.enc0(self.intro(ref_pad), lg0)
        del ref_in, ref_pad, lg0, lg0_raw
        x1 = self.enc1_strip(self.enc1_naf(self.down01(x0), lg1), lg1)
        del lg1
        x2 = self.down12(x1)
        x2 = x2 + self.ctx_proj(F.interpolate(wf, size=x2.shape[-2:], mode="bilinear", align_corners=False))
        x2 = self.mid_mdta(x2)
        for blk in self.mid_naf:
            x2 = blk(x2, lg2)
        del lg2

        x2f = x2.float()
        x2p = torch.cat(
            [
                x2f.mean(dim=(2, 3)),
                torch.sqrt(x2f.var(dim=(2, 3), unbiased=False) + 1e-6),
                x2f.amax(dim=(2, 3)),
            ],
            dim=1,
        ).to(x2.dtype)
        dp = 0.6 * torch.tanh(self.theta_head(x2p).float())
        dgrid = (
            0.6
            * torch.tanh(self.grid_head(F.adaptive_avg_pool2d(x2, (self.gh, self.gw))).float()).view(
                -1, 4, self.D, self.gh, self.gw
            )
        )
        p_star = p0 + dp.to(p0.dtype)
        grid_star = grid0 + dgrid.to(grid0.dtype)
        j_base, lg_star_raw, aux = self.physics.invert_from_grid(img, grid_star, guide, p_star, zero_off)

        lg0s, _, _ = _pad_to_mult(lg_star_raw, mult=4)
        lg1s = F.avg_pool2d(lg0s, 2, 2)
        dj_pad, _, _ = _pad_to_mult(j_base - j_base0, mult=4)
        del j_base0, lg_star_raw

        y1 = self.fuse1(torch.cat([self.up21(x2), x1], dim=1))
        del x1, x2
        for blk in self.dec1:
            y1 = blk(y1, lg1s)
        del lg1s

        y0 = self.fuse0(torch.cat([self.up10(y1), x0, dj_pad], dim=1))
        del y1, x0, dj_pad
        y0 = self.dec0(y0, lg0s)
        del lg0s
        with torch.amp.autocast("cuda", enabled=False):
            res = F.conv2d(
                y0.float(), self.outro.weight.float(), self.outro.bias.float(), padding=1
            )[:, :, :orig_h, :orig_w]
        del y0
        return grid_star, guide, p_star, j_base, aux, res

    @torch.no_grad()
    def prepare_fast_tta(self, x: torch.Tensor):
        """Run the single-pass closed-loop backbone once and freeze (grid*, guide*, p*)."""
        grid_star, guide_star, p_star, _, _, _ = self._run_backbone(x)
        return (grid_star.detach(), guide_star.detach(), p_star.detach())

    def invert_fast_tta(self, x: torch.Tensor, state, offset: torch.Tensor):
        """Zero-convolution Beer-Lambert + WB inversion from frozen closed-loop state."""
        grid_star, guide_star, p_star = state
        j_base, _, aux = self.physics.invert_from_grid(x, grid_star, guide_star, p_star, offset)
        return j_base, aux

    def forward(self, img: torch.Tensor):
        use_tta_path = (not self.training) and (
            self.tt_offset.requires_grad or bool((self.tt_offset != 0).any().item())
        )
        if use_tta_path:
            with torch.no_grad():
                grid_star, guide_star, p_star, _, aux_0, res_0 = self._run_backbone(img)
            j_base_cal, _, aux_cal = self.physics.invert_from_grid(
                img, grid_star, guide_star, p_star, self.tt_offset
            )
            res_cal = self.ortho(res_0.float(), aux_0) if self.ortho_phys else res_0.float()
            res_f32 = res_cal.float()
            j_out_f32 = j_base_cal.float() + res_f32
            aux_cal["j_raw"] = j_out_f32
            aux_cal["res_ortho"] = res_f32
            return j_out_f32.clamp(0.0, 1.0).to(img.dtype), aux_cal

        _, _, p_star, j_base, aux, res = self._run_backbone(img)
        res_f32 = self.ortho(res.float(), aux).float() if self.ortho_phys else res.float()
        j_out_f32 = j_base.float() + res_f32

        aux["j_raw"] = j_out_f32
        aux["res_ortho"] = res_f32
        aux["w_phys_override"] = 0.20
        aux["w_base_override"] = 0.15
        null_drift = (res.float() - res_f32).pow(2).mean()
        aux["reg_loss"] = 0.02 * (
            p_star[:, 9:12].float().pow(2).mean() + p_star[:, 12:15].float().pow(2).mean()
        ) + 0.05 * null_drift
        out = j_out_f32.to(img.dtype) if self.training else j_out_f32.clamp(0.0, 1.0).to(img.dtype)
        return out, aux


# ==============================================================================
# Paradigm 7 (v14): Lightweight Closed-Loop Physics + Full-Capacity Spectral U-Refiner
# ==============================================================================

def _fast_water_stats(x_low: torch.Tensor, z_low: torch.Tensor) -> torch.Tensor:
    """Sort-free 64x64 global + near/far range water statistics (24 scalars)."""
    with torch.amp.autocast("cuda", enabled=False):
        x64 = F.interpolate(x_low.float(), size=(64, 64), mode="area")
        z64 = F.interpolate(z_low.float().detach(), size=(64, 64), mode="bilinear", align_corners=False)
        xm = x64.mean(dim=(2, 3))
        xs = torch.sqrt(x64.var(dim=(2, 3), unbiased=False) + 1e-6)
        xmn = x64.amin(dim=(2, 3))
        xmx = x64.amax(dim=(2, 3))

        zmed = z64.mean(dim=(2, 3), keepdim=True)
        m_far = (z64 >= zmed).float()
        m_near = 1.0 - m_far
        far_m = (x64 * m_far).sum(dim=(2, 3)) / m_far.sum(dim=(2, 3)).clamp(min=1.0)
        near_m = (x64 * m_near).sum(dim=(2, 3)) / m_near.sum(dim=(2, 3)).clamp(min=1.0)
        far_v = (((x64 - far_m[:, :, None, None]) ** 2) * m_far).sum(dim=(2, 3)) / m_far.sum(dim=(2, 3)).clamp(min=1.0)
        near_v = (((x64 - near_m[:, :, None, None]) ** 2) * m_near).sum(dim=(2, 3)) / m_near.sum(dim=(2, 3)).clamp(min=1.0)
        stats = torch.cat(
            [xm, xs, xmn, xmx, near_m, torch.sqrt(near_v + 1e-6), far_m, torch.sqrt(far_v + 1e-6)],
            dim=1,
        )
    return stats.to(x_low.dtype)


class PhysicsFrontEndLite(nn.Module):
    """
    Compact Stage-1 Beer-Lambert + White-Balance + bounded cross-channel CCM estimator (~22K params).
    Reallocates parameter budget to the Stage-2 Spectral-Spatial U-Refiner while expanding global
    exposure/color freedom via diagonal affine WB (w_wb, o_wb) and optional off-diagonal CCM.
    """

    def __init__(
        self,
        c_s1: int = 32,
        grid_size: int = 32,
        grid_depth: int = 12,
        low_res: int = 256,
        t_min: float = 0.08,
        mlp_hid: int = 48,
    ):
        super().__init__()
        self.c_s1 = c_s1
        self.gh = self.gw = grid_size
        self.D = grid_depth
        self.low_res = low_res
        self.t_min = t_min

        self.stem = nn.Conv2d(3, 16, 3, 2, 1)
        self.b1 = DWBlock(16)
        self.d2 = Down(16, c_s1)
        self.b2 = DWBlock(c_s1)
        self.d3 = Down(c_s1, c_s1)
        self.b3 = DWBlock(c_s1)
        self.b4 = DWBlock(c_s1)
        self.pool_grid = nn.AdaptiveAvgPool2d((grid_size, grid_size)) if grid_size != low_res // 8 else nn.Identity()

        self.z_head = nn.Conv2d(c_s1, grid_depth, 1)
        nn.init.constant_(self.z_head.bias, -1.5)
        self.res_head = nn.Conv2d(c_s1, 3 * grid_depth, 1)
        nn.init.zeros_(self.res_head.weight)
        nn.init.zeros_(self.res_head.bias)

        self.glob = nn.Sequential(
            nn.Linear(3 * c_s1 + 24, mlp_hid),
            nn.GELU(),
            nn.Linear(mlp_hid, 15),
        )
        with torch.no_grad():
            self.glob[-1].bias.copy_(
                torch.tensor([-0.5, -1.0, -1.2, -0.5, -1.0, -1.2, -1.5, -0.5, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            )

        self.guide = nn.Sequential(
            nn.Conv2d(3, 3, 3, 1, 1, groups=3),
            nn.Conv2d(3, 12, 1),
            nn.GELU(),
            nn.Conv2d(12, 1, 1),
            nn.Sigmoid(),
        )

        self.blender = nn.Conv2d(9, 3, 1)
        nn.init.zeros_(self.blender.weight)
        nn.init.constant_(self.blender.bias, 1.0)

    def encode(self, img: torch.Tensor):
        x = F.interpolate(img, size=(self.low_res, self.low_res), mode="bilinear", align_corners=False)
        f = self.b1(self.stem(x))
        f = self.b2(self.d2(f))
        f = self.b4(self.b3(self.d3(f)))
        fg = self.pool_grid(f)
        b = img.shape[0]
        z_g = self.z_head(fg).view(b, 1, self.D, self.gh, self.gw)
        r_g = self.res_head(fg).view(b, 3, self.D, self.gh, self.gw)
        fused_grid = torch.cat([z_g, r_g], dim=1)

        z_low = F.softplus(z_g.mean(dim=2))
        f_mean = f.mean(dim=(2, 3))
        f_std = torch.sqrt(f.var(dim=(2, 3), unbiased=False) + 1e-6)
        f_max = f.amax(dim=(2, 3))
        stats = _fast_water_stats(x, z_low)
        p_init = self.glob(torch.cat([f_mean, f_std, f_max, stats], dim=1))
        guide = self.guide(img)
        return fused_grid, p_init, f, guide

    def invert_from_grid(
        self,
        img: torch.Tensor,
        fused_grid: torch.Tensor,
        guide: torch.Tensor,
        p15: torch.Tensor,
        tt_offset: torch.Tensor,
        ccm_off: torch.Tensor = None,
    ):
        sliced = slice_grid(fused_grid, guide)
        with torch.amp.autocast("cuda", enabled=False):
            img_f = img.float()
            p_phys = p15[:, :9].float() + tt_offset.float()
            beta_d = F.softplus(p_phys[:, 0:3]) + 1e-3
            beta_b = F.softplus(p_phys[:, 3:6]) + 1e-3
            b_inf = torch.sigmoid(p_phys[:, 6:9])
            w_wb = torch.exp(torch.tanh(p15[:, 9:12].float()) * 0.8)
            o_wb = torch.tanh(p15[:, 12:15].float()) * 0.25

            z = F.softplus(sliced[:, 0:1].float())
            delta = sliced[:, 1:4].float()
            bd = beta_d[:, :, None, None]
            bb = beta_b[:, :, None, None]
            binf = b_inf[:, :, None, None]

            log_t = -bd * z
            t = torch.exp((log_t + delta).clamp(max=0.0)).clamp(min=self.t_min, max=1.0)
            back = binf * (1.0 - torch.exp(-bb * z))
            j_phys_raw = ((img_f - back) / t).clamp(-0.25, 1.25)
            j_phys_c = j_phys_raw.clamp(0.0, 1.0)
            j_wb = w_wb[:, :, None, None] * j_phys_raw + o_wb[:, :, None, None]
            if ccm_off is not None:
                m = torch.tanh(ccm_off.float()) * 0.30
                r, g, b_ch = j_phys_raw[:, 0:1], j_phys_raw[:, 1:2], j_phys_raw[:, 2:3]
                dr = m[:, 0:1, None, None] * g + m[:, 1:2, None, None] * b_ch
                dg = m[:, 2:3, None, None] * r + m[:, 3:4, None, None] * b_ch
                db = m[:, 4:5, None, None] * r + m[:, 5:6, None, None] * g
                j_wb = j_wb + torch.cat([dr, dg, db], dim=1)
            j_wb = j_wb.clamp(-0.25, 1.25)
            log_gain = -torch.log(t)

        j_phys_c_dt = j_phys_c.to(img.dtype)
        log_gain_dt = log_gain.to(img.dtype)
        alpha = torch.sigmoid(self.blender(torch.cat([j_phys_c_dt, img, log_gain_dt], dim=1)))
        j_base = (alpha.float() * j_wb + (1.0 - alpha.float()) * img_f).to(img.dtype)

        aux = {
            "guide": guide,
            "z": z,
            "T": t,
            "B": back,
            "delta": delta,
            "log_t": log_t,
            "beta_d": beta_d,
            "beta_b": beta_b,
            "b_inf": b_inf,
            "w_wb": w_wb,
            "o_wb": o_wb,
            "j_phys": j_phys_c_dt,
            "j_base": j_base,
            "gate": alpha,
        }
        return j_base, log_gain_dt, aux

    def forward(self, img: torch.Tensor, tt_offset: torch.Tensor):
        fused_grid, p_init, water_feat, guide = self.encode(img)
        j_base, log_gain, aux = self.invert_from_grid(img, fused_grid, guide, p_init, tt_offset)
        return j_base, log_gain, water_feat, p_init, aux


class SeaSliceSpectralClosedLoopOrtho(nn.Module):
    """
    v14: Lightweight closed-loop optical + CCM feedback paired with a full-capacity
    Fourier Spectral + GainNAF U-Refiner (<=300K params, <6.25G FLOPs, <17.5ms) and
    exact optical tangent null-space projection in fp32.
    """

    def __init__(
        self,
        c_s1: int = 32,
        c0: int = 24,
        c1: int = 48,
        c2: int = 64,
        drop_path: float = 0.08,
        use_ortho: bool = True,
        ortho_ridge: float = 1e-6,
        grid_size: int = 32,
        grid_depth: int = 12,
    ):
        super().__init__()
        self.mode = "seaslice"
        self.ortho_phys = bool(use_ortho)
        self.gh = self.gw = grid_size
        self.D = grid_depth
        self.register_buffer("tt_offset", torch.zeros(9))
        self.physics = PhysicsFrontEndLite(
            c_s1=c_s1, grid_size=grid_size, grid_depth=grid_depth, low_res=256, t_min=0.08, mlp_hid=48
        )
        self.ortho = OrthoPhysProjector(ridge=ortho_ridge)

        # Stage-2 Spectral-Spatial U-Refiner
        self.intro = nn.Conv2d(12, c0, 3, 1, 1)
        self.enc0 = GainNAFBlock(c0, dw_k=3, drop_path=0.0)
        self.down01 = nn.Conv2d(c0, c1, 2, stride=2)

        self.enc1 = GainNAFBlock(c1, dw_k=5, drop_path=drop_path * 0.4)
        self.spec1_enc = SpectralBlock(c1, drop_path=drop_path * 0.4)
        self.down12 = nn.Conv2d(c1, c2, 2, stride=2)

        self.ctx_proj = nn.Conv2d(c_s1, c2, 1)
        self.mid_naf = nn.ModuleList([GainNAFBlock(c2, dw_k=5, drop_path=drop_path) for _ in range(3)])
        self.mid_spec = nn.ModuleList([SpectralBlock(c2, drop_path=drop_path) for _ in range(2)])

        # Closed-loop bottleneck heads (15 optical/WB updates + 6 cross-channel CCM offsets)
        self.theta_head = nn.Sequential(nn.Linear(3 * c2, 48), nn.GELU(), nn.Linear(48, 21))
        nn.init.zeros_(self.theta_head[-1].weight)
        nn.init.zeros_(self.theta_head[-1].bias)
        self.grid_head = nn.Conv2d(c2, 4 * grid_depth, 1)
        nn.init.zeros_(self.grid_head.weight)
        nn.init.zeros_(self.grid_head.bias)

        # Decoder re-conditioned on updated optical log-gain and physics delta
        self.up21 = nn.Sequential(nn.Conv2d(c2, c1 * 4, 1), nn.PixelShuffle(2))
        self.fuse1 = nn.Conv2d(c1 * 2, c1, 1)
        self.dec1 = GainNAFBlock(c1, dw_k=5, drop_path=drop_path * 0.5)
        self.spec1_dec = SpectralBlock(c1, drop_path=drop_path * 0.5)

        self.up10 = nn.Sequential(nn.Conv2d(c1, c0 * 4, 1), nn.PixelShuffle(2))
        self.fuse0 = nn.Conv2d(c0 * 2 + 3, c0, 1)
        self.dec0 = GainNAFBlock(c0, dw_k=3, drop_path=0.0)
        self.outro = nn.Conv2d(c0, 3, 3, 1, 1)
        nn.init.zeros_(self.outro.weight)
        nn.init.zeros_(self.outro.bias)

    def _run_backbone(self, img: torch.Tensor):
        grid0, p0, wf, guide = self.physics.encode(img)
        zero_off = self.tt_offset.new_zeros(9)
        j_base0, lg0_raw, _ = self.physics.invert_from_grid(img, grid0, guide, p0, zero_off)

        ref_in = torch.cat([j_base0, img, rgb_to_opponent(j_base0), lg0_raw], dim=1)
        ref_pad, orig_h, orig_w = _pad_to_mult(ref_in, mult=4)
        lg0, _, _ = _pad_to_mult(lg0_raw, mult=4)
        lg1 = F.avg_pool2d(lg0, 2, 2)
        lg2 = F.avg_pool2d(lg1, 2, 2)

        x0 = self.enc0(self.intro(ref_pad), lg0)
        del ref_in, ref_pad, lg0, lg0_raw
        x1 = self.spec1_enc(self.enc1(self.down01(x0), lg1))
        del lg1
        x2 = self.down12(x1)
        x2 = x2 + self.ctx_proj(F.interpolate(wf, size=x2.shape[-2:], mode="bilinear", align_corners=False))
        for i, blk in enumerate(self.mid_naf):
            x2 = blk(x2, lg2)
            if i < len(self.mid_spec):
                x2 = self.mid_spec[i](x2)
        del lg2

        x2f = x2.float()
        x2p = torch.cat(
            [
                x2f.mean(dim=(2, 3)),
                torch.sqrt(x2f.var(dim=(2, 3), unbiased=False) + 1e-6),
                x2f.amax(dim=(2, 3)),
            ],
            dim=1,
        ).to(x2.dtype)
        th = self.theta_head(x2p)
        dp = 1.0 * torch.tanh(th[:, :15].float())
        ccm_off = th[:, 15:21].float()
        dgrid = (
            0.6
            * torch.tanh(self.grid_head(F.adaptive_avg_pool2d(x2, (self.gh, self.gw))).float()).view(
                -1, 4, self.D, self.gh, self.gw
            )
        )
        p_star = p0 + dp.to(p0.dtype)
        grid_star = grid0 + dgrid.to(grid0.dtype)
        j_base, lg_star_raw, aux = self.physics.invert_from_grid(
            img, grid_star, guide, p_star, zero_off, ccm_off=ccm_off
        )

        lg0s, _, _ = _pad_to_mult(lg_star_raw, mult=4)
        lg1s = F.avg_pool2d(lg0s, 2, 2)
        dj_pad, _, _ = _pad_to_mult(j_base - j_base0, mult=4)
        del j_base0, lg_star_raw

        y1 = self.spec1_dec(self.dec1(self.fuse1(torch.cat([self.up21(x2), x1], dim=1)), lg1s))
        del x1, x2, lg1s

        y0 = self.fuse0(torch.cat([self.up10(y1), x0, dj_pad], dim=1))
        del y1, x0, dj_pad
        y0 = self.dec0(y0, lg0s)
        del lg0s
        with torch.amp.autocast("cuda", enabled=False):
            res = F.conv2d(
                y0.float(), self.outro.weight.float(), self.outro.bias.float(), padding=1
            )[:, :, :orig_h, :orig_w]
        del y0
        return grid_star, guide, p_star, ccm_off, j_base, aux, res

    @torch.no_grad()
    def prepare_fast_tta(self, x: torch.Tensor):
        """Run the single-pass closed-loop backbone once and freeze (grid*, guide*, p*, ccm*)."""
        grid_star, guide_star, p_star, ccm_star, _, _, _ = self._run_backbone(x)
        return (grid_star.detach(), guide_star.detach(), p_star.detach(), ccm_star.detach())

    def invert_fast_tta(self, x: torch.Tensor, state, offset: torch.Tensor):
        """Zero-convolution Beer-Lambert + WB + CCM inversion from frozen closed-loop state."""
        grid_star, guide_star, p_star, ccm_star = state
        j_base, _, aux = self.physics.invert_from_grid(
            x, grid_star, guide_star, p_star, offset, ccm_off=ccm_star
        )
        return j_base, aux

    def forward(self, img: torch.Tensor):
        use_tta_path = (not self.training) and (
            self.tt_offset.requires_grad or bool((self.tt_offset != 0).any().item())
        )
        if use_tta_path:
            with torch.no_grad():
                grid_star, guide_star, p_star, ccm_star, _, aux_0, res_0 = self._run_backbone(img)
            j_base_cal, _, aux_cal = self.physics.invert_from_grid(
                img, grid_star, guide_star, p_star, self.tt_offset, ccm_off=ccm_star
            )
            res_cal = self.ortho(res_0.float(), aux_0) if self.ortho_phys else res_0.float()
            res_f32 = res_cal.float()
            j_out_f32 = j_base_cal.float() + res_f32
            aux_cal["j_raw"] = j_out_f32
            aux_cal["res_ortho"] = res_f32
            return j_out_f32.clamp(0.0, 1.0).to(img.dtype), aux_cal

        _, _, p_star, ccm_off, j_base, aux, res = self._run_backbone(img)
        res_f32 = self.ortho(res.float(), aux).float() if self.ortho_phys else res.float()
        j_out_f32 = j_base.float() + res_f32

        aux["j_raw"] = j_out_f32
        aux["res_ortho"] = res_f32
        aux["w_rmse_override"] = 0.55
        aux["w_ssim_override"] = 0.38
        aux["w_vgg_override"] = 0.012
        aux["w_phys_override"] = 0.08
        aux["w_base_override"] = 0.22
        null_drift = (res.float() - res_f32).pow(2).mean()
        aux["reg_loss"] = 0.002 * (
            p_star[:, 9:12].float().pow(2).mean()
            + p_star[:, 12:15].float().pow(2).mean()
            + ccm_off.float().pow(2).mean()
        ) + 0.03 * null_drift
        out = j_out_f32.to(img.dtype) if self.training else j_out_f32.clamp(0.0, 1.0).to(img.dtype)
        return out, aux


# ==============================================================================
# Paradigm 8 (v15): Turbo Spectral Closed-Loop + Vectorized Ortho
# ==============================================================================

_TURBO_GRID_CACHE: dict = {}


def _fp32_ctx():
    """Avoid autocast context-manager overhead during standard fp32 inference/training."""
    return torch.amp.autocast("cuda", enabled=False) if torch.is_autocast_enabled() else nullcontext()


def _fast_slice_grid(grid: torch.Tensor, guide: torch.Tensor) -> torch.Tensor:
    """
    Fast bilateral grid slicing with cached spatial coordinate mesh and fp32 safety.
    grid:  (B, C, D, gh, gw)
    guide: (B, 1, H, W) in [0, 1]
    returns (B, C, H, W)
    """
    b, _, h, w = guide.shape
    dev = guide.device
    dt = torch.float32 if torch.is_autocast_enabled() else guide.dtype
    key = (h, w, dev.type, dev.index, dt)
    xy = _TURBO_GRID_CACHE.get(key)
    if xy is None:
        ys = torch.linspace(-1.0, 1.0, h, device=dev, dtype=dt)
        xs = torch.linspace(-1.0, 1.0, w, device=dev, dtype=dt)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        xy = torch.stack([gx, gy], dim=-1).unsqueeze(0)
        _TURBO_GRID_CACHE[key] = xy
    with _fp32_ctx():
        gf = guide.float() if guide.dtype != dt else guide
        gr = grid.float() if grid.dtype != dt else grid
        gz = (gf[:, 0] * 2.0 - 1.0).unsqueeze(-1)
        coords = torch.cat([xy.expand(b, h, w, 2), gz], dim=-1).unsqueeze(1)
        out = F.grid_sample(
            gr,
            coords,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )[:, :, 0]
    return out.to(guide.dtype) if out.dtype != guide.dtype else out


class TurboBlock(nn.Module):
    """Ultra-low-dispatch 6-op gated spatial block preserving fp16 activations."""

    def __init__(self, c: int, dw_k: int = 5, expand: int = 2, drop_path: float = 0.0):
        super().__init__()
        self.dw = nn.Conv2d(c, c, dw_k, 1, dw_k // 2, groups=c)
        self.pw1 = nn.Conv2d(c, c * expand * 2, 1)
        self.pw2 = nn.Conv2d(c * expand, c, 1)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.dp = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y1, y2 = self.pw1(self.dw(x)).chunk(2, dim=1)
        y = self.pw2(y1 * y2)
        beta = self.beta if self.beta.dtype == y.dtype else self.beta.to(y.dtype)
        return x + self.dp(y * beta)


class FastSpectralBlock(nn.Module):
    """Zero-overhead fp32 / autocast-safe 2D Fourier spectral mixing block preserving fp16 activations."""

    def __init__(self, c: int, drop_path: float = 0.0):
        super().__init__()
        self.f1 = nn.Conv2d(2 * c, c, 1)
        self.f2 = nn.Conv2d(c, 2 * c, 1)
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.dp = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        if torch.is_autocast_enabled():
            with torch.amp.autocast("cuda", enabled=False):
                xf = torch.fft.rfft2(x.float(), norm="ortho")
                re, im = self.f2(F.gelu(self.f1(torch.cat([xf.real, xf.imag], dim=1)))).chunk(2, dim=1)
                out = torch.fft.irfft2(torch.complex(re, im), s=(h, w), norm="ortho").to(x.dtype)
        else:
            xf = torch.fft.rfft2(x, norm="ortho")
            re, im = self.f2(F.gelu(self.f1(torch.cat([xf.real, xf.imag], dim=1)))).chunk(2, dim=1)
            out = torch.fft.irfft2(torch.complex(re, im), s=(h, w), norm="ortho")
        gamma = self.gamma if self.gamma.dtype == x.dtype else self.gamma.to(x.dtype)
        return x + self.dp(out * gamma)


class FastOrthoPhysProjector(nn.Module):
    """
    Vectorized fp32-safe orthogonal projection onto the complement of the per-channel
    4-mode revised-UIFM (Sea-thru) first-order optical tangent subspace span{u0, u1, u2, u3}.
    """

    def __init__(self, ridge: float = 1e-6):
        super().__init__()
        self.ridge = float(ridge)
        self.register_buffer("eye4", torch.eye(4).view(1, 1, 4, 4), persistent=False)

    def _build_basis_flat(self, aux: dict) -> torch.Tensor:
        with _fp32_ctx():
            z = aux["z"].float().detach()
            t = aux["T"].float().detach().clamp(min=0.10)
            bb = aux["beta_b"].float().detach()[:, :, None, None]
            jp = aux["j_phys"].float().detach()
            gate = aux.get("gate", 1.0)
            if torch.is_tensor(gate):
                gate = gate.float().detach()

            inv_t = 1.0 / t
            exp_bbz = torch.exp((-bb * z).clamp(min=-20.0, max=0.0))

            u1 = (gate * (1.0 - exp_bbz) * inv_t).clamp(-10.0, 10.0)
            u2 = (gate * z * exp_bbz * inv_t).clamp(-10.0, 10.0)
            u3 = (gate * z * jp).clamp(-10.0, 10.0)

            u1 = u1 * torch.rsqrt(u1.pow(2).mean(dim=(-2, -1), keepdim=True) + 1e-6)
            u2 = u2 * torch.rsqrt(u2.pow(2).mean(dim=(-2, -1), keepdim=True) + 1e-6)
            u3 = u3 * torch.rsqrt(u3.pow(2).mean(dim=(-2, -1), keepdim=True) + 1e-6)
            u0 = torch.ones_like(u1)
            u_flat = torch.stack([u0, u1, u2, u3], dim=2).flatten(-2)
        return u_flat

    @torch.no_grad()
    def prepare(self, aux: dict):
        with _fp32_ctx():
            u_flat = self._build_basis_flat(aux)
            hw = float(u_flat.shape[-1])
            gram = torch.matmul(u_flat, u_flat.transpose(-1, -2)) / hw + self.ridge * self.eye4.float()
        return (u_flat, gram)

    def parallel_component(self, res: torch.Tensor, aux_or_state) -> torch.Tensor:
        state = self.prepare(aux_or_state) if isinstance(aux_or_state, dict) else aux_or_state
        u_flat, gram = state
        with _fp32_ctx():
            r_flat = res.float().flatten(-2)
            hw = float(r_flat.shape[-1])
            rhs = torch.matmul(u_flat, r_flat.unsqueeze(-1)) / hw
            coeff = torch.linalg.solve(gram.float(), rhs.float())
            par_flat = torch.matmul(u_flat.transpose(-1, -2), coeff).squeeze(-1)
            return par_flat.view_as(res)

    def project(self, res: torch.Tensor, state) -> torch.Tensor:
        u_flat, gram = state
        orig_dtype = res.dtype
        with _fp32_ctx():
            r = res.float() if orig_dtype != torch.float32 else res
            r_flat = r.flatten(-2)
            hw = float(r_flat.shape[-1])
            rhs = torch.matmul(u_flat, r_flat.unsqueeze(-1)) / hw
            coeff = torch.linalg.solve(gram.float(), rhs.float())
            par = torch.matmul(u_flat.transpose(-1, -2), coeff).squeeze(-1).view_as(r)
            out = r - par
        return out.to(orig_dtype) if orig_dtype != torch.float32 else out

    def forward(self, res: torch.Tensor, aux: dict) -> torch.Tensor:
        return self.project(res, self.prepare(aux))

    @torch.no_grad()
    def optical_energy_ratio(self, res: torch.Tensor, aux_or_state) -> float:
        with _fp32_ctx():
            r = res.float()
            par = self.parallel_component(r, aux_or_state)
            ratio = par.pow(2).sum() / (r.pow(2).sum() + 1e-12)
        return float(ratio.item())


class PhysicsFrontEndTurbo(nn.Module):
    """Low-dispatch Stage-1 Beer-Lambert + WB + CCM estimator matching TurboV15b."""

    def __init__(
        self,
        c_s1: int = 32,
        grid_size: int = 32,
        grid_depth: int = 12,
        low_res: int = 256,
        t_min: float = 0.08,
        mlp_hid: int = 48,
    ):
        super().__init__()
        self.c_s1 = c_s1
        self.gh = self.gw = grid_size
        self.D = grid_depth
        self.low_res = low_res
        self.t_min = t_min

        self.s1_stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1),
            nn.GELU(),
            nn.Conv2d(16, c_s1, 3, 2, 1),
            nn.GELU(),
            nn.Conv2d(c_s1, c_s1, 3, 2, 1),
            nn.GELU(),
            nn.Conv2d(c_s1, c_s1, 3, 1, 1),
            nn.GELU(),
        )
        self.pool_grid = nn.AdaptiveAvgPool2d((grid_size, grid_size)) if grid_size != low_res // 8 else nn.Identity()

        self.z_head = nn.Conv2d(c_s1, grid_depth, 1)
        nn.init.constant_(self.z_head.bias, -1.5)
        self.res_head = nn.Conv2d(c_s1, 3 * grid_depth, 1)
        nn.init.zeros_(self.res_head.weight)
        nn.init.zeros_(self.res_head.bias)

        self.glob = nn.Sequential(
            nn.Linear(2 * c_s1, mlp_hid),
            nn.GELU(),
            nn.Linear(mlp_hid, 15),
        )
        with torch.no_grad():
            self.glob[-1].bias.copy_(
                torch.tensor([-0.5, -1.0, -1.2, -0.5, -1.0, -1.2, -1.5, -0.5, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            )

        self.guide = nn.Sequential(
            nn.Conv2d(3, 12, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(12, 1, 1),
            nn.Sigmoid(),
        )

        self.blender = nn.Conv2d(9, 3, 1)
        nn.init.zeros_(self.blender.weight)
        nn.init.constant_(self.blender.bias, 1.0)

    def encode(self, img: torch.Tensor):
        x = img if img.shape[-2:] == (self.low_res, self.low_res) else F.interpolate(
            img, size=(self.low_res, self.low_res), mode="bilinear", align_corners=False
        )
        f = self.s1_stem(x)
        fg = self.pool_grid(f)
        b = img.shape[0]
        fused_grid = torch.cat(
            [
                self.z_head(fg).view(b, 1, self.D, self.gh, self.gw),
                self.res_head(fg).view(b, 3, self.D, self.gh, self.gw),
            ],
            dim=1,
        )
        p_init = self.glob(torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1))
        guide = self.guide(img)
        return fused_grid, p_init, f, guide

    def invert_from_grid(
        self,
        img: torch.Tensor,
        fused_grid: torch.Tensor,
        guide: torch.Tensor,
        p15: torch.Tensor,
        tt_offset: torch.Tensor,
        ccm_off: torch.Tensor = None,
    ):
        sliced = _fast_slice_grid(fused_grid, guide)
        with _fp32_ctx():
            img_f = img.float() if img.dtype != torch.float32 else img
            p15_f = p15.float() if p15.dtype != torch.float32 else p15
            p_phys = p15_f[:, :9] + (tt_offset.float() if tt_offset.dtype != torch.float32 else tt_offset)
            beta_d = F.softplus(p_phys[:, 0:3]) + 1e-3
            beta_b = F.softplus(p_phys[:, 3:6]) + 1e-3
            b_inf = torch.sigmoid(p_phys[:, 6:9])
            w_wb = torch.exp(torch.tanh(p15_f[:, 9:12]) * 0.8)
            o_wb = torch.tanh(p15_f[:, 12:15]) * 0.25

            z = F.softplus(sliced[:, 0:1].float())
            delta = sliced[:, 1:4].float()
            bd = beta_d[:, :, None, None]
            bb = beta_b[:, :, None, None]
            binf = b_inf[:, :, None, None]

            log_t = -bd * z
            t = torch.exp((log_t + delta).clamp(max=0.0)).clamp(min=self.t_min, max=1.0)
            back = binf * (1.0 - torch.exp(-bb * z))
            j_phys_raw = ((img_f - back) / t).clamp(-0.25, 1.25)
            j_phys_c = j_phys_raw.clamp(0.0, 1.0)
            j_wb = w_wb[:, :, None, None] * j_phys_raw + o_wb[:, :, None, None]
            if ccm_off is not None:
                m = torch.tanh(ccm_off.float()) * 0.30
                r, g, b_ch = j_phys_raw[:, 0:1], j_phys_raw[:, 1:2], j_phys_raw[:, 2:3]
                dr = m[:, 0:1, None, None] * g + m[:, 1:2, None, None] * b_ch
                dg = m[:, 2:3, None, None] * r + m[:, 3:4, None, None] * b_ch
                db = m[:, 4:5, None, None] * r + m[:, 5:6, None, None] * g
                j_wb = j_wb + torch.cat([dr, dg, db], dim=1)
            j_wb = j_wb.clamp(-0.25, 1.25)
            log_gain = -torch.log(t)

        j_phys_c_dt = j_phys_c.to(img.dtype) if img.dtype != torch.float32 else j_phys_c
        log_gain_dt = log_gain.to(img.dtype) if img.dtype != torch.float32 else log_gain
        alpha = torch.sigmoid(self.blender(torch.cat([j_phys_c_dt, img, log_gain_dt], dim=1)))
        j_base = (alpha.float() * j_wb + (1.0 - alpha.float()) * img_f).to(img.dtype)

        aux = {
            "guide": guide,
            "z": z,
            "T": t,
            "B": back,
            "delta": delta,
            "log_t": log_t,
            "beta_d": beta_d,
            "beta_b": beta_b,
            "b_inf": b_inf,
            "w_wb": w_wb,
            "o_wb": o_wb,
            "j_phys": j_phys_c_dt,
            "j_base": j_base,
            "gate": alpha,
        }
        return j_base, log_gain_dt, aux

    def forward(self, img: torch.Tensor, tt_offset: torch.Tensor):
        fused_grid, p_init, water_feat, guide = self.encode(img)
        j_base, log_gain, aux = self.invert_from_grid(img, fused_grid, guide, p_init, tt_offset)
        return j_base, log_gain, water_feat, p_init, aux


class SeaSliceTurboSpectralOrtho(nn.Module):
    """
    v15: Single-pass closed-loop optical + CCM feedback paired with a fast
    Fourier Spectral + TurboBlock U-Refiner (<=300K params, <5G FLOPs, <16ms @256 fp32)
    and vectorized exact optical tangent null-space projection in fp32.
    """

    def __init__(
        self,
        c_s1: int = 32,
        c0: int = 24,
        c1: int = 48,
        c2: int = 72,
        drop_path: float = 0.08,
        use_ortho: bool = True,
        ortho_ridge: float = 1e-6,
        grid_size: int = 32,
        grid_depth: int = 12,
    ):
        super().__init__()
        self.mode = "seaslice"
        self.ortho_phys = bool(use_ortho)
        self.gh = self.gw = grid_size
        self.D = grid_depth
        self.register_buffer("tt_offset", torch.zeros(9))
        self.physics = PhysicsFrontEndTurbo(
            c_s1=c_s1, grid_size=grid_size, grid_depth=grid_depth, low_res=256, t_min=0.08, mlp_hid=48
        )
        self.ortho = FastOrthoPhysProjector(ridge=ortho_ridge)

        # Stage-2 Encoder directly from padded img (3 ch) -> zero full-res opponent/cat overhead
        self.intro = nn.Conv2d(3, c0, 3, 1, 1)
        self.enc0 = TurboBlock(c0, dw_k=3, expand=2, drop_path=0.0)
        self.down01 = nn.Conv2d(c0, c1, 2, stride=2)

        self.enc1 = TurboBlock(c1, dw_k=5, expand=2, drop_path=drop_path * 0.4)
        self.spec1_enc = FastSpectralBlock(c1, drop_path=drop_path * 0.4)
        self.down12 = nn.Conv2d(c1, c2, 2, stride=2)

        self.ctx_proj = nn.Conv2d(c_s1, c2, 1)
        self.mid_turbo = nn.ModuleList([TurboBlock(c2, dw_k=5, expand=2, drop_path=drop_path) for _ in range(3)])
        self.mid_spec = nn.ModuleList([FastSpectralBlock(c2, drop_path=drop_path) for _ in range(2)])

        # Closed-loop bottleneck heads (15 optical/WB updates + 6 cross-channel CCM offsets)
        self.theta_head = nn.Sequential(nn.Linear(2 * c2, 48), nn.GELU(), nn.Linear(48, 21))
        nn.init.zeros_(self.theta_head[-1].weight)
        nn.init.zeros_(self.theta_head[-1].bias)
        self.grid_head = nn.Conv2d(c2, 4 * grid_depth, 1)
        nn.init.zeros_(self.grid_head.weight)
        nn.init.zeros_(self.grid_head.bias)

        # Decoder re-conditioned on single-pass closed-loop j_base and optical log-gain
        self.up21 = nn.Sequential(nn.Conv2d(c2, c1 * 4, 1), nn.PixelShuffle(2))
        self.fuse1 = nn.Conv2d(c1 * 2 + 3, c1, 1)
        self.dec1 = TurboBlock(c1, dw_k=5, expand=2, drop_path=drop_path * 0.5)
        self.spec1_dec = FastSpectralBlock(c1, drop_path=drop_path * 0.5)

        self.up10 = nn.Sequential(nn.Conv2d(c1, c0 * 4, 1), nn.PixelShuffle(2))
        self.fuse0 = nn.Conv2d(c0 * 2 + 6, c0, 1)
        self.dec0 = TurboBlock(c0, dw_k=3, expand=2, drop_path=0.0)
        self.outro = nn.Conv2d(c0, 3, 3, 1, 1)
        nn.init.zeros_(self.outro.weight)
        nn.init.zeros_(self.outro.bias)

    def _run_backbone(self, img: torch.Tensor):
        grid0, p0, wf, guide = self.physics.encode(img)
        zero_off = self.tt_offset.new_zeros(9)

        ip, orig_h, orig_w = _pad_to_mult(img, mult=4)
        x0 = self.enc0(self.intro(ip))
        del ip
        x1 = self.spec1_enc(self.enc1(self.down01(x0)))
        x2 = self.down12(x1)
        x2 = x2 + self.ctx_proj(F.interpolate(wf, size=x2.shape[-2:], mode="bilinear", align_corners=False))
        del wf
        for i, blk in enumerate(self.mid_turbo):
            x2 = blk(x2)
            if i < len(self.mid_spec):
                x2 = self.mid_spec[i](x2)

        x2p = torch.cat([x2.mean(dim=(2, 3)), x2.amax(dim=(2, 3))], dim=1)
        th = self.theta_head(x2p).float()
        x2_g = F.avg_pool2d(x2, 2, 2) if x2.shape[-2:] == (2 * self.gh, 2 * self.gw) else F.adaptive_avg_pool2d(x2, (self.gh, self.gw))
        gp_raw = self.grid_head(x2_g).float()
        del x2_g
        with _fp32_ctx():
            dp = 1.0 * torch.tanh(th[:, :15])
            ccm_off = th[:, 15:21]
            dgrid = 0.6 * torch.tanh(gp_raw).view(-1, 4, self.D, self.gh, self.gw)
            p_star = p0.float() + dp
            grid_star = grid0.float() + dgrid
        del grid0, p0, x2p, th, dp, gp_raw, dgrid

        j_base, lg_star_raw, aux = self.physics.invert_from_grid(
            img, grid_star.to(guide.dtype), guide, p_star.to(guide.dtype), zero_off, ccm_off=ccm_off
        )

        jb_pad, _, _ = _pad_to_mult(j_base, mult=4)
        lg0s, _, _ = _pad_to_mult(lg_star_raw, mult=4)
        del lg_star_raw
        lg1 = F.avg_pool2d(lg0s, 2, 2)

        y1 = self.spec1_dec(self.dec1(self.fuse1(torch.cat([self.up21(x2), x1, lg1], dim=1))))
        del x1, x2, lg1

        y0 = self.dec0(self.fuse0(torch.cat([self.up10(y1), x0, jb_pad, lg0s], dim=1)))
        del y1, x0, jb_pad, lg0s
        with _fp32_ctx():
            res = F.conv2d(
                y0.float(), self.outro.weight.float(), self.outro.bias.float(), padding=1
            )[:, :, :orig_h, :orig_w]
        del y0
        return grid_star.to(guide.dtype), guide, p_star.to(guide.dtype), ccm_off, j_base, aux, res

    @torch.no_grad()
    def prepare_fast_tta(self, x: torch.Tensor):
        """Run the single-pass closed-loop backbone once and freeze (grid*, guide*, p*, ccm*)."""
        grid_star, guide_star, p_star, ccm_star, _, _, _ = self._run_backbone(x)
        return (grid_star.detach(), guide_star.detach(), p_star.detach(), ccm_star.detach())

    def invert_fast_tta(self, x: torch.Tensor, state, offset: torch.Tensor):
        """Zero-convolution Beer-Lambert + WB + CCM inversion from frozen closed-loop state."""
        grid_star, guide_star, p_star, ccm_star = state
        j_base, _, aux = self.physics.invert_from_grid(
            x, grid_star, guide_star, p_star, offset, ccm_off=ccm_star
        )
        return j_base, aux

    def forward(self, img: torch.Tensor):
        use_tta_path = (not self.training) and (
            self.tt_offset.requires_grad or bool((self.tt_offset != 0).any().item())
        )
        if use_tta_path:
            with torch.no_grad():
                grid_star, guide_star, p_star, ccm_star, _, aux_0, res_0 = self._run_backbone(img)
            j_base_cal, _, aux_cal = self.physics.invert_from_grid(
                img, grid_star, guide_star, p_star, self.tt_offset, ccm_off=ccm_star
            )
            res_cal = self.ortho(res_0.float(), aux_0) if self.ortho_phys else res_0.float()
            res_f32 = res_cal.float()
            j_out_f32 = j_base_cal.float() + res_f32
            aux_cal["j_raw"] = j_out_f32
            aux_cal["res_ortho"] = res_f32
            return j_out_f32.clamp(0.0, 1.0).to(img.dtype), aux_cal

        _, _, p_star, ccm_off, j_base, aux, res = self._run_backbone(img)
        res_f32 = self.ortho(res.float(), aux).float() if self.ortho_phys else res.float()
        j_out_f32 = j_base.float() + res_f32

        aux["j_raw"] = j_out_f32
        aux["res_ortho"] = res_f32
        aux["w_rmse_override"] = 0.55
        aux["w_ssim_override"] = 0.38
        aux["w_vgg_override"] = 0.012
        aux["w_phys_override"] = 0.08
        aux["w_base_override"] = 0.22
        null_drift = (res.float() - res_f32).pow(2).mean()
        aux["reg_loss"] = 0.002 * (
            p_star[:, 9:12].float().pow(2).mean()
            + p_star[:, 12:15].float().pow(2).mean()
            + ccm_off.float().pow(2).mean()
        ) + 0.03 * null_drift
        out = j_out_f32.to(img.dtype) if self.training else j_out_f32.clamp(0.0, 1.0).to(img.dtype)
        return out, aux




