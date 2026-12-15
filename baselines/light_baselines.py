"""
Lightweight baselines for fair same-split comparison against SeaSlice:
  1. TinyUNet: matched-parameter (~30K) depthwise-separable U-Net regressing residual image directly.
  2. ShallowUWnet: faithful Naik et al. (AAAI'21 Workshop) lightweight UIE baseline (~220K params).
Both pad inputs to multiples of 16 during native-resolution eval and return (out, aux).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _pad_to_16(x: torch.Tensor):
    _, _, h, w = x.shape
    ph = (16 - h % 16) % 16
    pw = (16 - w % 16) % 16
    if ph == 0 and pw == 0:
        return x, h, w
    return F.pad(x, (0, pw, 0, ph), mode="reflect"), h, w


class _DWRes(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1, groups=c),
            nn.Conv2d(c, c, 1),
            nn.GELU(),
            nn.Conv2d(c, c, 3, 1, 1, groups=c),
            nn.Conv2d(c, c, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class TinyUNet(nn.Module):
    """Matched-parameter (~30K) full-resolution pixel-regression U-Net."""

    def __init__(self, c: int = 16):
        super().__init__()
        self.in_conv = nn.Sequential(nn.Conv2d(3, c, 3, 1, 1), nn.GELU())
        self.e1 = _DWRes(c)
        self.d1 = nn.Sequential(nn.Conv2d(c, c, 3, 2, 1, groups=c), nn.Conv2d(c, 2 * c, 1))
        self.e2 = _DWRes(2 * c)
        self.d2 = nn.Sequential(nn.Conv2d(2 * c, 2 * c, 3, 2, 1, groups=2 * c), nn.Conv2d(2 * c, 4 * c, 1))
        self.mid = nn.Sequential(_DWRes(4 * c), _DWRes(4 * c))
        self.u2 = nn.Conv2d(4 * c, 2 * c, 1)
        self.dec2 = _DWRes(2 * c)
        self.u1 = nn.Conv2d(2 * c, c, 1)
        self.dec1 = _DWRes(c)
        self.out_conv = nn.Conv2d(c, 3, 3, 1, 1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, img: torch.Tensor):
        x, h, w = _pad_to_16(img)
        f1 = self.e1(self.in_conv(x))
        f2 = self.e2(self.d1(f1))
        fm = self.mid(self.d2(f2))
        g2 = self.dec2(F.interpolate(self.u2(fm), size=f2.shape[-2:], mode="bilinear", align_corners=False) + f2)
        g1 = self.dec1(F.interpolate(self.u1(g2), size=f1.shape[-2:], mode="bilinear", align_corners=False) + f1)
        j_raw = x + self.out_conv(g1)
        j_raw = j_raw[:, :, :h, :w]
        out = j_raw if self.training else j_raw.clamp(0.0, 1.0)
        return out, {"j_raw": j_raw}


class _ShallowBlock(nn.Module):
    def __init__(self, in_c: int = 64, ch: int = 64):
        super().__init__()
        self.c1 = nn.Conv2d(in_c, ch, 3, 1, 1)
        self.c2 = nn.Conv2d(ch, ch, 3, 1, 1)
        self.c3 = nn.Conv2d(ch, ch, 3, 1, 1)
        self.drop = nn.Dropout2d(0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.c1(x), inplace=True)
        y = F.relu(self.c2(y), inplace=True)
        y = self.drop(F.relu(self.c3(y), inplace=True))
        return y


class ShallowUWnet(nn.Module):
    """Shallow-UWnet (Naik et al., AAAI'21 Workshop): 3 residual conv blocks with dense skip concat."""

    def __init__(self, ch: int = 64):
        super().__init__()
        self.head = nn.Conv2d(3, ch, 3, 1, 1)
        self.b1 = _ShallowBlock(ch, ch)
        self.b2 = _ShallowBlock(ch + 3, ch)
        self.b3 = _ShallowBlock(ch + 3, ch)
        self.tail = nn.Conv2d(ch + 3, 3, 3, 1, 1)

    def forward(self, img: torch.Tensor):
        f0 = F.relu(self.head(img), inplace=True)
        f1 = self.b1(f0) + f0
        f2 = self.b2(torch.cat([img, f1], dim=1)) + f1
        f3 = self.b3(torch.cat([img, f2], dim=1)) + f2
        j_raw = self.tail(torch.cat([img, f3], dim=1))
        out = j_raw if self.training else j_raw.clamp(0.0, 1.0)
        return out, {"j_raw": j_raw}
