"""A feed-forward local correlation refiner. Coordinates are in original pixels."""

import torch
from torch import nn
from torch.nn import functional as F


def _block(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False),
                         nn.GroupNorm(4, b), nn.SiLU())


class Refiner(nn.Module):
    """Vote for a common displacement with many small descriptors in the template."""

    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(_block(2, 16, 2), _block(16, 24), _block(24, 32),
                                    nn.Conv2d(32, 64, 3, padding=1))
        # A stride-2 alignment grid. Aggregate evidence at fixed offsets around the click.
        u = torch.tensor([3, 8, 13, 18, 23, 28])
        i, j = torch.meshgrid(u, u, indexing="ij")
        self.register_buffer("ref_index", (32*i+j).flatten())
        y, x = torch.meshgrid(torch.arange(49), torch.arange(49), indexing="ij")
        self.register_buffer("at", (80*i+j).reshape(-1, 1) + (80*y+x).flatten())
        self.register_buffer("grid", torch.stack([x-24, y-24], -1).reshape(-1, 2).float()*2)
        self.vote = nn.Sequential(_block(40, 32), _block(32, 16), nn.Conv2d(16, 1, 1))
        self.confidence = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 1))

    def features(self, image):
        a = image[:, None].float() / 255.
        # High-pass evidence makes the descriptors less sensitive to slow changes in exposure.
        detail = a - F.avg_pool2d(a, 9, 1, 4, count_include_pad=False)
        x = torch.cat([(a-.5)*2, detail*12], 1).contiguous(memory_format=torch.channels_last)
        y = self.encode(x)
        return F.normalize(y.flatten(2), dim=1, eps=1e-5)

    def template(self, image):
        return self.features(image).index_select(2, self.ref_index).transpose(1, 2)

    def locate(self, template, image):
        keys = self.features(image)
        pairs = torch.bmm(template, keys)
        corr = pairs.gather(2, self.at.expand(len(image), -1, -1)).view(-1, 36, 49, 49)
        center = corr.view(-1, 6, 6, 49, 49)[:, 2:4, 2:4].mean((1, 2))
        avg = corr.mean(1)
        prior = self.grid.view(49, 49, 2).square().sum(2) / 48**2
        info = torch.stack([center, avg, corr.amax(1), prior.to(avg.dtype).expand_as(avg)], 1)
        vote = self.vote(torch.cat([corr, info], 1).contiguous(memory_format=torch.channels_last))
        logits = vote.flatten(1).float() + 8 * avg.flatten(1).float()
        return self.decode(logits, avg.flatten(1).float(), center.flatten(1).float())

    def decode(self, logits, avg, center):
        # Subpixel location within a single peak. Do not interpolate across repeated motifs.
        high, which = logits.max(1)
        peak = self.grid[which]
        distance = (self.grid[None] - peak[:, None]).abs().amax(-1)
        prob = logits.masked_fill(distance > 4, -torch.inf).softmax(-1)
        shift = (prob[..., None] * self.grid).sum(1)
        other = logits.masked_fill(distance <= 8, -torch.inf).amax(1)
        stats = torch.stack([high/10, (high-other)/5, (logits.logsumexp(1)-high)/5,
                             (avg*prob).sum(1), (center*prob).sum(1),
                             avg.std(1), peak.norm(dim=-1)/48, (prob**2).sum(1)], 1)
        conf = self.confidence(stats.detach()).float().flatten()
        return logits, shift, conf

    def forward(self, reference, image):
        return self.locate(self.template(reference), image)


def correction(values):
    _, shift, confidence = values
    return shift * confidence.sigmoid()[:, None]


def losses(values, target, grid, motion_weight, length=4):
    """Supervise point error and error in the displacement between consecutive frames."""
    logits, shift, conf = values
    valid = target.abs().amax(1) <= 48
    def mean(x, keep):
        return (x * keep).sum()/keep.sum().clamp_min(1)
    def huber(x):
        return F.smooth_l1_loss(x, torch.zeros_like(x), reduction="none").mean(-1)

    gt = (-(grid[None]-target[:, None]).square().sum(-1)/(2*1.4**2)).softmax(1)
    match = mean(-(gt*logits.log_softmax(1)).sum(1), valid)
    error = correction(values) - target
    position = mean(huber(error), valid)
    ok = valid.view(-1, length)
    step = mean(huber(error.view(-1, length, 2).diff(dim=1)), ok[:, 1:] & ok[:, :-1])
    improves = (shift.detach()-target).norm(dim=1) < target.norm(dim=1)
    confidence = F.binary_cross_entropy_with_logits(conf, (valid & improves).float())
    loss = position + .5 * match + motion_weight * step + .2 * confidence
    return loss, torch.stack([loss, position, match, step, confidence]).detach()
