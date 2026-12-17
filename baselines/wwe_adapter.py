"""Wrap the official WWE-UIE model for a shared-budget, locally trained control."""
from torch import nn
from .wwe_official.model import myModel


class WWEControl(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.net = myModel(in_channels=3, feature_channels=width, use_white_balance=True)

    def forward(self, img):
        raw = self.net(img)
        # Match shared image-space terms. No fabricated physics outputs.
        aux = dict(j_raw=raw, w_rmse_override=0.55, w_ssim_override=0.38, w_vgg_override=0.012)
        return (raw if self.training else raw.clamp(0, 1)), aux
