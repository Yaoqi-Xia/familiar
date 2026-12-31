"""Supervision and label-free decoding on the letterboxed 56 x 56 grid."""

import torch
from torch import nn
from torch.nn import functional as F


class Objective(nn.Module):
    def __init__(self, visibility_weights):
        super().__init__()
        y, x = torch.meshgrid(torch.arange(56), torch.arange(56), indexing="ij")
        self.register_buffer("grid", torch.stack([x, y]).flatten(1).float())
        self.register_buffer("weights", visibility_weights.float())

    def forward(self, output, points, visibility):
        logits, offsets, classes = output
        # Mask invisible points before constructing targets, even for off-screen infinities.
        visible = (visibility == 0).float()
        count = visible.sum().clamp_min(1)
        center = torch.where(visible[..., None].bool(), (points + .5) / 4 - .5, 0)
        delta = center.unsqueeze(-1) - self.grid
        target = (-delta.square().sum(dim=-2) / (2 * .70**2)).softmax(-1)
        heat = -(target * logits.log_softmax(-1)).sum(-1)
        # Nearby cells all learn a residual, so a neighboring peak can still localize.
        off = F.smooth_l1_loss(offsets, delta, reduction="none").mean(-2)
        off = (target * off).sum(-1)
        expected = (logits.softmax(-1).unsqueeze(-2) * (self.grid + offsets)).sum(-1)
        pos = F.smooth_l1_loss(expected, center, reduction="none").mean(-1)
        cls = F.cross_entropy(classes.flatten(0, 2), visibility.flatten(), weight=self.weights)
        terms = [(term * visible).sum() / count for term in (heat, off, pos)]
        return sum(terms) + .5 * cls

    def decode(self, output):
        logits, offsets, classes = output
        # Select a mode before averaging. Never average across distant candidates.
        peak = self.grid.T[logits.argmax(-1)]
        nearby = (self.grid - peak.unsqueeze(-1)).abs().amax(-2) <= 1
        prob = logits.masked_fill(~nearby, -torch.inf).softmax(-1)
        center = (prob.unsqueeze(-2) * (self.grid + offsets)).sum(-1)
        return (center + .5) * 4 - .5, classes.argmax(-1)
