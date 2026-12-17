"""
SeaSlice: Physics-Factorized Bilateral Grid Network for Lightweight Underwater Image Enhancement.

Supports main model ('seaslice') and clean architectural ablations:
  - mode='seaslice':   1-ch z + 3-ch sparse delta (fused 4-ch grid) + 9 global scalars (revised IFM)
  - mode='simplified': 1-ch z + 3-ch sparse delta + 6 global scalars (beta_B == beta_D)
  - mode='full_t':     unconstrained 3-ch log_T + 3-ch B (fused 6-ch grid), no rank-1 constraint
  - mode='affine':     HDRNet-style unconstrained 12-ch affine bilateral grid (3x4 color matrix)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .scan import TOScan, mip_prior


class DWBlock(nn.Module):
    """Depthwise 3x3 + pointwise FFN residual block."""

    def __init__(self, c: int, expand: int = 2):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 3, 1, 1, groups=c)
        self.pw1 = nn.Conv2d(c, c * expand, 1)
        self.pw2 = nn.Conv2d(c * expand, c, 1)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pw2(self.act(self.pw1(self.dw(x))))


class Down(nn.Module):
    """Depthwise-separable stride-2 downsampling."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.dw = nn.Conv2d(cin, cin, 3, 2, 1, groups=cin)
        self.pw = nn.Conv2d(cin, cout, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


def slice_grid(grid: torch.Tensor, guide: torch.Tensor) -> torch.Tensor:
    """
    Trilinear slicing of a 3D bilateral grid (B, C, D, h, w) using full-res guide (B, 1, H, W) in [0, 1].
    Returns (B, C, H, W).
    """
    b, _, H, W = guide.shape
    ys = torch.linspace(-1.0, 1.0, H, device=guide.device, dtype=guide.dtype)
    xs = torch.linspace(-1.0, 1.0, W, device=guide.device, dtype=guide.dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack(
        [xx.expand(b, H, W), yy.expand(b, H, W), guide[:, 0] * 2.0 - 1.0],
        dim=-1,
    )
    out = F.grid_sample(
        grid, coords.unsqueeze(1), mode="bilinear", padding_mode="border", align_corners=True
    )
    return out[:, :, 0]


class GainGatedRefine(nn.Module):
    """
    Full-resolution lean depthwise-separable refinement gated by analytically known noise gain log(1/T).
    """

    def __init__(self, use_gain_gate: bool = True):
        super().__init__()
        self.use_gain_gate = use_gain_gate
        self.dw = nn.Conv2d(6, 6, 3, 1, 1, groups=6)
        self.pw1 = nn.Conv2d(6, 12, 1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(12, 3, 1)
        nn.init.zeros_(self.pw2.weight)
        nn.init.zeros_(self.pw2.bias)

        if use_gain_gate:
            self.gate_proj = nn.Conv2d(3, 3, 1)
            nn.init.constant_(self.gate_proj.weight, 0.5)
            nn.init.zeros_(self.gate_proj.bias)

    def forward(self, j_phys: torch.Tensor, log_gain: torch.Tensor):
        inp = torch.cat([j_phys.clamp(-0.5, 1.5), log_gain], dim=1)
        res = self.pw2(self.act(self.pw1(self.dw(inp))))
        if self.use_gain_gate:
            gate = torch.sigmoid(self.gate_proj(log_gain))
            return j_phys + gate * res, gate
        return j_phys + res, None


class SeaSlice(nn.Module):
    VALID_MODES = ("seaslice", "simplified", "full_t", "affine")

    def __init__(
        self,
        c: int = 32,
        grid_size: int = 16,
        grid_depth: int = 8,
        low_res: int = 256,
        t_min: float = 0.05,
        mode: str = "seaslice",
        scan_mode: str = "none",
        use_residual: bool = True,
        use_gain_gate: bool = True,
    ):
        super().__init__()
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unknown mode '{mode}', expected one of {self.VALID_MODES}")
        self.c = c
        self.gh = self.gw = grid_size
        self.D = grid_depth
        self.low_res = low_res
        self.t_min = t_min
        self.mode = mode
        self.use_residual = use_residual
        self.use_gain_gate = use_gain_gate

        # Low-res encoder: 256 -> 128 -> 64 -> 32
        self.stem = nn.Conv2d(3, 16, 3, 2, 1)
        self.b1 = DWBlock(16)
        self.d2 = Down(16, c)
        self.b2 = DWBlock(c)
        self.d3 = Down(c, c)
        self.b3 = DWBlock(c)
        self.scan = TOScan(c, mode=scan_mode)
        self.b4 = DWBlock(c)
        self.pool_grid = (
            nn.AdaptiveAvgPool2d((grid_size, grid_size))
            if grid_size != low_res // 8
            else nn.Identity()
        )

        # Grid heads
        if mode in ("seaslice", "simplified"):
            # Fused 4-ch grid: 1-ch range z + 3-ch sparse log-T residual delta
            self.z_head = nn.Conv2d(c, grid_depth, 1)
            nn.init.constant_(self.z_head.bias, -1.5)
            self.res_head = nn.Conv2d(c, 3 * grid_depth, 1)
            nn.init.zeros_(self.res_head.weight)
            nn.init.zeros_(self.res_head.bias)

            n_glob = 9 if mode == "seaslice" else 6
            self.glob = nn.Sequential(nn.Linear(c, c), nn.GELU(), nn.Linear(c, n_glob))
            if mode == "seaslice":
                # Physical prior init: beta_R > beta_G > beta_B, low initial backscatter
                init_b = torch.tensor([-0.5, -1.0, -1.2, -0.5, -1.0, -1.2, -1.5, -0.5, -0.5])
            else:
                init_b = torch.tensor([-0.5, -1.0, -1.2, -1.5, -0.5, -0.5])
            with torch.no_grad():
                self.glob[-1].bias.copy_(init_b)
        elif mode == "full_t":
            # Fused 6-ch grid: 3-ch log_T + 3-ch B (unconstrained per-channel)
            self.full_head = nn.Conv2d(c, 6 * grid_depth, 1)
            nn.init.zeros_(self.full_head.weight)
            with torch.no_grad():
                # Init log_T ~ -0.1, B ~ 0.05
                b_init = torch.cat([
                    torch.full((3 * grid_depth,), -0.1),
                    torch.full((3 * grid_depth,), -2.9),
                ])
                self.full_head.bias.copy_(b_init)
        elif mode == "affine":
            # HDRNet-style 12-ch affine grid (3x4 per cell), initialized near identity
            self.affine_head = nn.Conv2d(c, 12 * grid_depth, 1)
            nn.init.zeros_(self.affine_head.weight)
            with torch.no_grad():
                eye34 = torch.tensor(
                    [1.0, 0.0, 0.0, 0.0,
                     0.0, 1.0, 0.0, 0.0,
                     0.0, 0.0, 1.0, 0.0]
                ).view(12, 1).expand(12, grid_depth).reshape(-1)
                self.affine_head.bias.copy_(eye34)

        # Optional test-time offsets on the 9 global scalars (active in 'seaslice' mode)
        self.register_buffer("tt_offset", torch.zeros(9))

        # Full-resolution guide map
        self.guide = nn.Sequential(
            nn.Conv2d(3, 8, 1),
            nn.GELU(),
            nn.Conv2d(8, 1, 1),
            nn.Sigmoid(),
        )

        # Full-resolution gain-gated refinement
        self.refine = GainGatedRefine(use_gain_gate=use_gain_gate)

    def estimate(self, img: torch.Tensor):
        x = F.interpolate(img, size=(self.low_res, self.low_res), mode="bilinear", align_corners=False)
        key = F.interpolate(mip_prior(x), size=(self.low_res // 8, self.low_res // 8), mode="area")

        f = self.b1(self.stem(x))
        f = self.b2(self.d2(f))
        f = self.b3(self.d3(f))
        f = self.b4(self.scan(f, key))
        fg = self.pool_grid(f)
        b = img.shape[0]

        if self.mode in ("seaslice", "simplified"):
            z_g = self.z_head(fg).view(b, 1, self.D, self.gh, self.gw)
            r_g = self.res_head(fg).view(b, 3, self.D, self.gh, self.gw)
            fused_grid = torch.cat([z_g, r_g], dim=1)  # (B, 4, D, gh, gw)
            p = self.glob(f.mean((2, 3)))
            if self.mode == "seaslice":
                p = p + self.tt_offset
                beta_d = F.softplus(p[:, 0:3]) + 1e-3
                beta_b = F.softplus(p[:, 3:6]) + 1e-3
                b_inf = torch.sigmoid(p[:, 6:9])
            else:
                beta_d = F.softplus(p[:, 0:3]) + 1e-3
                beta_b = beta_d
                b_inf = torch.sigmoid(p[:, 3:6])
            return fused_grid, (beta_d, beta_b, b_inf)
        elif self.mode == "full_t":
            fused_grid = self.full_head(fg).view(b, 6, self.D, self.gh, self.gw)
            return fused_grid, None
        else:
            fused_grid = self.affine_head(fg).view(b, 12, self.D, self.gh, self.gw)
            return fused_grid, None

    def forward(self, img: torch.Tensor):
        fused_grid, scalars = self.estimate(img)
        g = self.guide(img)
        sliced = slice_grid(fused_grid, g)  # Single grid_sample call at full resolution

        aux = {"guide": g}
        if self.mode in ("seaslice", "simplified"):
            beta_d, beta_b, b_inf = scalars
            # Physics division strictly in float32 for numerical stability under AMP
            with torch.amp.autocast("cuda", enabled=False):
                img_f = img.float()
                z = F.softplus(sliced[:, 0:1].float())
                delta = sliced[:, 1:4].float() if self.use_residual else torch.zeros(
                    img.shape[0], 3, img.shape[2], img.shape[3], device=img.device, dtype=torch.float32
                )
                bd = beta_d.float()[:, :, None, None]
                bb = beta_b.float()[:, :, None, None]
                binf = b_inf.float()[:, :, None, None]

                log_t = -bd * z  # Rank-1 by construction
                t = torch.exp((log_t + delta).clamp(max=0.0)).clamp(min=self.t_min, max=1.0)
                back = binf * (1.0 - torch.exp(-bb * z))
                j_phys = (img_f - back) / t
                log_gain = -torch.log(t)
            j_phys = j_phys.to(img.dtype)
            log_gain = log_gain.to(img.dtype)
            aux.update(
                z=z, T=t, B=back, delta=delta, log_t=log_t,
                beta_d=beta_d, beta_b=beta_b, b_inf=b_inf,
            )
        elif self.mode == "full_t":
            with torch.amp.autocast("cuda", enabled=False):
                img_f = img.float()
                log_t = -F.softplus(sliced[:, 0:3].float())
                t = torch.exp(log_t).clamp(min=self.t_min, max=1.0)
                back = torch.sigmoid(sliced[:, 3:6].float())
                j_phys = (img_f - back) / t
                log_gain = -torch.log(t)
            j_phys = j_phys.to(img.dtype)
            log_gain = log_gain.to(img.dtype)
            aux.update(T=t, B=back, log_t=log_t)
        else:  # 'affine'
            # 12 channels -> 3x4 affine color matrix per pixel
            m = sliced.view(img.shape[0], 3, 4, img.shape[2], img.shape[3])
            j_phys = (m[:, :, :3] * img.unsqueeze(1)).sum(dim=2) + m[:, :, 3]
            log_gain = torch.zeros_like(j_phys)

        if not self.use_gain_gate:
            log_gain = torch.zeros_like(j_phys)

        j_raw, gate = self.refine(j_phys, log_gain)
        aux["j_raw"] = j_raw
        aux["j_phys"] = j_phys
        if gate is not None:
            aux["gate"] = gate

        out = j_raw if self.training else j_raw.clamp(0.0, 1.0)
        return out, aux
