"""SeaSlice v18. Keep v16 frozen while evaluating shared RGB reliability."""
import torch
from torch import nn
from torch.nn import functional as F

from .v16 import SeaSliceV16, _fp32_ctx, _pad_to_mult


class Reliability(nn.Module):
    def __init__(self):
        super().__init__()
        self.raw = nn.Parameter(torch.zeros(2))
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, gain, back):
        a, c = F.softplus(self.raw).unbind()
        return torch.sigmoid(self.bias - a * gain - c * back)


class SeaSliceV18(SeaSliceV16):
    def __init__(self, variant, drop_path=0.08, control="shared"):
        super().__init__(variant, drop_path=drop_path)
        if control not in ("shared", "constant", "permuted", "separate", "generic"):
            raise ValueError(control)
        self.control = control
        if variant == "E":
            self.theta_head = nn.Sequential(nn.Linear(192, 40), nn.GELU(), nn.Linear(40, 21))
            nn.init.zeros_(self.theta_head[-1].weight)
            nn.init.zeros_(self.theta_head[-1].bias)
        self.reliability = Reliability()
        if control == "separate":
            self.second = Reliability()
        self.hint = nn.Conv2d(3, 64, 1, bias=False)
        self.strength = nn.Parameter(torch.zeros(()))
        self.shift = nn.Parameter(torch.zeros(()))

    def guidance(self, img, gain, back):
        x = F.adaptive_avg_pool2d(img.float(), gain.shape[-2:])
        if self.control == "generic":
            a, b = self.reliability.raw.unbind()
            r = torch.sigmoid(a * gain + b * back + self.reliability.bias)
        else:
            r = self.reliability(gain, back)
        if self.control == "constant":
            r = torch.full_like(r, 0.5)
        elif self.control == "permuted":
            r = r.roll(1, dims=1)
        mean = (x * r).sum(1, keepdim=True) / r.sum(1, keepdim=True).clamp_min(1e-8)
        hint = (1 - r) * (mean - x)
        gate = self.second(gain, back) if self.control == "separate" else r
        return hint, gate

    def _run_backbone(self, img):
        grid0, p0, water, guide = self.physics.encode(img)
        gain0, back0 = self._preview(grid0, p0, guide)
        ctx = self.ctx_proj(torch.cat((water, gain0.to(water.dtype), back0.to(water.dtype)), dim=1))

        with _fp32_ctx():
            hint, gate = self.guidance(img, gain0, back0)
        ctx = ctx + self.hint(hint.to(water.dtype))
        padded, h, w = _pad_to_mult(img, mult=4)
        x0 = self.enc0(self.intro(padded))
        x1 = self.spec1_enc(self.enc1(self.down01(x0)))
        x2 = self.down12(x1)
        size = x2.shape[-2:]
        x2 = x2 + F.interpolate(ctx, size=size, mode="bilinear", align_corners=False)
        if self.variant == "P":
            gain2 = F.interpolate(gain0, size=size, mode="bilinear", align_corners=False)
        for i, block in enumerate(self.mid_turbo):
            x2 = block(x2, gain2) if self.variant == "P" else block(x2)
            if i < len(self.mid_spec):
                x2 = self.mid_spec[i](x2)

        # Preserve mean and max, adding the per-channel spread used by v14.
        stats = x2.float()
        var, mean = torch.var_mean(stats, dim=(2, 3), unbiased=False)
        pooled = torch.cat((mean, (var + 1e-6).sqrt(), stats.amax((2, 3))), dim=1)
        del stats
        theta = self.theta_head(pooled).float()
        p = p0.float() + theta[:, :15].tanh()
        ccm = theta[:, 15:]
        grid_step = self.grid_head(F.adaptive_avg_pool2d(x2, (self.gh, self.gw)))
        grid = grid0.float() + 0.6 * grid_step.float().tanh().reshape_as(grid0)

        # Keep the initial and updated optical estimates separate. TTA changes
        # only the latter via the inherited v15 forward and invert_fast_tta.
        base, gain, aux = self.physics.invert_from_grid(
            img, grid, guide, p, self.tt_offset.new_zeros(9), ccm_off=ccm
        )
        gain_full, _, _ = _pad_to_mult(gain, mult=4)
        gain1 = F.avg_pool2d(gain_full, 2, 2)
        y1 = self.fuse1(torch.cat((self.up21(x2), x1, gain1.to(x1.dtype)), dim=1))
        del x1, x2
        y1 = self.dec1(y1, gain1) if self.gain_decoder else self.dec1(y1)
        y1 = self.spec1_dec(y1)
        base_pad, _, _ = _pad_to_mult(base, mult=4)
        y0 = self.fuse0(torch.cat((self.up10(y1), x0, base_pad.to(x0.dtype),
                                  gain_full.to(x0.dtype)), dim=1))
        del x0, y1
        y0 = self.dec0(y0)
        with _fp32_ctx():
            residual = self.outro(y0.float())[:, :, :h, :w]
            scale = 1 + torch.tanh(self.strength * gate + self.shift)
            residual = residual * F.interpolate(scale, size=(h, w), mode="bilinear", align_corners=False)
        aux["reliability"] = gate
        return grid, guide, p, ccm, base, aux, residual
