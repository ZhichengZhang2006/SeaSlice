"""Mechanism controls for v16. Keep widths and trainable tensor shapes fixed."""
import torch
from .v16 import SeaSliceV16


class NoPreview(SeaSliceV16):
    """Replace six initial optical preview channels by zero, including P gain modulation."""
    def _preview(self, grid, p, guide):
        zero = grid.new_zeros((grid.shape[0], 3, self.gh, self.gw), dtype=torch.float32)
        return zero, zero


class LearnedPreview(SeaSliceV16):
    """Generic six-channel local signal with no extra weights or optical equations."""
    def _preview(self, grid, p, guide):
        # Four grid channels at two pooled depth ranges. Match six input channels.
        n = grid.shape[2] // 2
        return grid[:, :3, :n].float().mean(2), grid[:, 1:, n:].float().mean(2)
