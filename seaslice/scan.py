"""
Transmission-Ordered selective Scan (TO-Scan) using exact Hillis-Steele associative scan.
No custom CUDA kernels; runs natively in PyTorch and is AMP-safe (scan executes in fp32).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def associative_scan(a: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """
    Exact parallel prefix scan (Hillis-Steele) for the linear recurrence:
        h_t = a_t * h_{t-1} + u_t,   h_0 = u_0
    a, u: (B, C, N). Executed strictly in float32 to prevent AMP overflow/underflow.
    """
    orig_dtype = u.dtype
    with torch.amp.autocast("cuda", enabled=False):
        a_cur = a.float().clone()
        u_cur = u.float().clone()
        n = u_cur.shape[-1]
        steps = math.ceil(math.log2(max(n, 2)))
        for s in range(steps):
            offset = 1 << s
            if offset >= n:
                break
            a_prev = a_cur[..., :-offset]
            u_prev = u_cur[..., :-offset]
            a_next = a_cur[..., offset:]
            u_next = u_cur[..., offset:]
            # Combine (a2, u2) o (a1, u1) = (a2 * a1, a2 * u1 + u2) out-of-place for autograd
            u_cur = torch.cat([u_cur[..., :offset], a_next * u_prev + u_next], dim=-1)
            a_cur = torch.cat([a_cur[..., :offset], a_next * a_prev], dim=-1)
    return u_cur.to(orig_dtype)


def mip_prior(img: torch.Tensor, k: int = 7) -> torch.Tensor:
    """
    Learning-free Maximum Intensity Prior (Carlevaris-Bianco et al., 2010):
      max_Omega(R) - max_Omega(G, B)
    Larger value -> red is less attenuated -> closer / clearer region.
    """
    r = F.max_pool2d(img[:, 0:1], k, 1, k // 2)
    gb = F.max_pool2d(img[:, 1:3].amax(dim=1, keepdim=True), k, 1, k // 2)
    return r - gb


class TOScan(nn.Module):
    """
    Transmission-Ordered selective Scan.
    Modes:
      - 'mip_desc': sort tokens clear -> murky (descending MIP)
      - 'mip_asc':  sort tokens murky -> clear (ascending MIP)
      - 'raster':   row-major order (no sorting)
      - 'bidir':    average forward (clear->murky) and backward (murky->clear) scans
      - 'none':     pure local mixing conv (no SSM scan)
    """

    VALID_MODES = ("mip_desc", "mip_asc", "raster", "bidir", "none")

    def __init__(self, c: int, mode: str = "mip_desc"):
        super().__init__()
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unknown scan mode '{mode}', expected one of {self.VALID_MODES}")
        self.mode = mode
        self.norm = nn.GroupNorm(1, c)
        self.local = nn.Conv2d(c, c, 3, 1, 1, groups=c)
        if mode != "none":
            self.in_proj = nn.Conv2d(c, 2 * c, 1)
            self.delta = nn.Conv2d(c, c, 1)
            # Initialize delta bias to -2.0 so initial retention a = exp(-softplus(-2)) ~= 0.88
            nn.init.constant_(self.delta.bias, -2.0)
        self.out = nn.Conv2d(c, c, 1)

    def _run_scan(self, a: torch.Tensor, u: torch.Tensor, idx: torch.Tensor = None) -> torch.Tensor:
        if idx is not None:
            u_s = torch.gather(u, 2, idx)
            a_s = torch.gather(a, 2, idx)
            h_s = associative_scan(a_s, u_s)
            return torch.empty_like(h_s).scatter_(2, idx, h_s)
        return associative_scan(a, u)

    def forward(self, x: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        y = self.local(self.norm(x))
        if self.mode == "none":
            return x + self.out(F.gelu(y))

        u, g = self.in_proj(y).chunk(2, dim=1)
        # Selective retention factor a in (0, 1)
        a = torch.exp(-F.softplus(self.delta(y))).flatten(2)
        u_flat = u.flatten(2)

        if self.mode == "raster":
            hid = self._run_scan(a, u_flat, None)
        elif self.mode == "mip_desc":
            idx = torch.argsort(key.flatten(2), dim=-1, descending=True).expand(-1, c, -1)
            hid = self._run_scan(a, u_flat, idx)
        elif self.mode == "mip_asc":
            idx = torch.argsort(key.flatten(2), dim=-1, descending=False).expand(-1, c, -1)
            hid = self._run_scan(a, u_flat, idx)
        elif self.mode == "bidir":
            idx_desc = torch.argsort(key.flatten(2), dim=-1, descending=True).expand(-1, c, -1)
            idx_asc = torch.flip(idx_desc, dims=[-1])
            hid = 0.5 * (self._run_scan(a, u_flat, idx_desc) + self._run_scan(a, u_flat, idx_asc))

        hid = hid.view(b, c, h, w)
        return x + self.out(hid * torch.sigmoid(g))
