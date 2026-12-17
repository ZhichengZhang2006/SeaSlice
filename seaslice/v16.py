"""SeaSlice v16 performance and efficiency variants with v15-compatible outputs."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from seaslice.exp_models import SeaSliceTurboSpectralOrtho, _fast_slice_grid, _fp32_ctx
from seaslice.pro_model import GainNAFBlock, _pad_to_mult


class SeaSliceV16(SeaSliceTurboSpectralOrtho):
    """Predict feedback from a grid-resolution optical preview, then invert once at H x W.

    P keeps gain modulation in the bottleneck and half-resolution decoder.
    E keeps the two bottleneck Fourier mixers and narrows high-resolution features.
    """

    def __init__(self, variant="P", *, drop_path=0.08, use_ortho=True, ortho_ridge=1e-6,
                 gain_decoder=False):
        widths = {"P": (24, 48, 64), "E": (16, 32, 64)}
        if variant not in widths:
            raise ValueError("variant must be 'P' or 'E'")
        c0, c1, c2 = widths[variant]
        super().__init__(c0=c0, c1=c1, c2=c2, drop_path=drop_path,
                         use_ortho=use_ortho, ortho_ridge=ortho_ridge)
        self.variant = variant

        # Project at 32 x 32 before upsampling. Both estimates depend on
        # the actual initial grid and global optical coefficients.
        self.ctx_proj = nn.Conv2d(self.physics.c_s1 + 6, c2, 1)
        self.theta_head[0] = nn.Linear(3 * c2, 48)

        if variant == "P":
            self.mid_turbo = nn.ModuleList(
                GainNAFBlock(c2, dw_k=5, drop_path=drop_path) for _ in range(3)
            )
        else:
            self.spec1_enc = nn.Identity()
            self.spec1_dec = nn.Identity()
        self.gain_decoder = variant == "P" or gain_decoder
        if self.gain_decoder:
            self.dec1 = GainNAFBlock(c1, dw_k=5, drop_path=drop_path * 0.5)

    def _preview(self, grid, p, guide):
        # A coarse sample of the *initial* grid, not the downsampled final output.
        # No RGB reconstruction, white balance, CCM or blending at this stage.
        guide_small = F.adaptive_avg_pool2d(guide, (self.gh, self.gw))
        with _fp32_ctx():
            sliced = _fast_slice_grid(grid.float(), guide_small.float())
            z = F.softplus(sliced[:, :1])
            rates = F.softplus(p[:, :6].float())[:, :, None, None] + 1e-3
            extinction, scatter = (rates * z).chunk(2, dim=1)
            gain = (extinction - sliced[:, 1:]).clamp(0.0, -math.log(self.physics.t_min))
            back = torch.sigmoid(p[:, 6:9].float())[:, :, None, None] * (-torch.expm1(-scatter))
        return gain, back

    def _run_backbone(self, img):
        grid0, p0, water, guide = self.physics.encode(img)
        gain0, back0 = self._preview(grid0, p0, guide)
        ctx = self.ctx_proj(torch.cat((water, gain0.to(water.dtype), back0.to(water.dtype)), dim=1))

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
        return grid, guide, p, ccm, base, aux, residual
