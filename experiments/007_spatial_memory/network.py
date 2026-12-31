"""Causal anchor tracker. The network sees only RGB, initial clicks and its own state."""

import math

import torch
from torch import nn
from torch.nn import functional as F


WIDTH = 192
HEADS = 3
SLOTS = 8


def position_grid(n, bands):
    axis = (torch.arange(n) + .5) / n
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    phase = torch.stack([x, y], dim=0)[:, None] * torch.linspace(1, 12, bands)[:, None, None] * math.pi
    return torch.cat([phase.sin(), phase.cos()], dim=1).flatten(0, 1)


def sample(feature, points):
    """Read image or feature-grid pixel centers, in 224-pixel letterbox coordinates."""
    grid = (points.float() + .5) / 112 - 1
    return F.grid_sample(feature.float(), grid.unsqueeze(1), align_corners=False)[:, :, 0].transpose(1, 2)


def conv(a, b, stride):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.GroupNorm(8, b), nn.GELU())


class VisualEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv(3, 32, 2), conv(32, 64, 2), conv(64, 64, 1))
        self.patch = nn.Sequential(conv(64, 128, 2), nn.Conv2d(128, WIDTH, 2, 2))
        self.register_buffer("position", position_grid(14, WIDTH // 4).flatten(1).T)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(WIDTH, HEADS, WIDTH * 4, 0., activation="gelu",
                                       batch_first=True, norm_first=True)
            for _ in range(6)
        ])
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, rgb):
        fine = self.stem(rgb)
        x = self.patch(fine).flatten(2).transpose(1, 2)
        x = x + self.position.to(x.dtype)
        for layer in self.blocks:
            x = layer(x)
        return fine, self.norm(x)


class MemoryBlock(nn.Module):
    """Read the frame for each anchor independently, then mix its nine state tokens."""

    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH))
        self.kv = nn.Linear(WIDTH, 2 * WIDTH)
        self.read = nn.Linear(WIDTH, WIDTH)
        self.mix = nn.TransformerEncoderLayer(WIDTH, HEADS, WIDTH * 4, 0.,
                                              activation="gelu", batch_first=True, norm_first=True)
        self.gate = nn.Linear(WIDTH, WIDTH)
        self.norm = nn.LayerNorm(WIDTH)

    def project(self, vision):
        b, t, n, _ = vision.shape
        # Share image keys and values across queries, never across times.
        return self.kv(vision).reshape(b, t, n, 2, HEADS, WIDTH // HEADS).permute(1, 3, 0, 4, 2, 5)

    def forward(self, state, kv):
        b = kv.size(1)
        q = self.query(state).reshape(b, -1, HEADS, WIDTH // HEADS).transpose(1, 2)
        read = F.scaled_dot_product_attention(q, kv[0], kv[1])
        read = self.read(read.transpose(1, 2).reshape_as(state))
        proposal = self.mix(state + read)
        gate = self.gate(proposal).sigmoid()
        return self.norm(state + gate * (proposal - state))


class RenderingHead(nn.Module):
    """Decode a dense score and two local offsets, plus three visibility logits."""

    def __init__(self):
        super().__init__()
        self.register_buffer("coords", position_grid(56, 8))
        self.context = nn.Linear(WIDTH, 48)
        self.keys = nn.Sequential(conv(64 + 48 + 32, 96, 1), nn.Conv2d(96, 96, 1))
        self.queries = nn.Sequential(nn.LayerNorm(WIDTH * 2), nn.Linear(WIDTH * 2, WIDTH),
                                     nn.GELU(), nn.Linear(WIDTH, 3 * 96))
        self.visibility = nn.Sequential(nn.LayerNorm(WIDTH * 2), nn.Linear(WIDTH * 2, 128),
                                        nn.GELU(), nn.Linear(128, 3))

    def forward(self, fine, tokens, agents, reference):
        b, t, n, d = agents.shape
        context = self.context(tokens).reshape(b * t, 14, 14, 48).permute(0, 3, 1, 2)
        context = F.interpolate(context, size=56, mode="bilinear", align_corners=False)
        coords = self.coords.to(fine.dtype).expand(b * t, -1, -1, -1)
        keys = self.keys(torch.cat([fine, context, coords], dim=1)).flatten(2)
        desc = torch.cat([agents, reference[:, None].expand(-1, t, -1, -1)], dim=-1)
        q = self.queries(desc).reshape(b * t, n * 3, 96)
        scores = torch.bmm(q, keys).reshape(b, t, n, 3, 56 * 56).float() / math.sqrt(96)
        return scores[:, :, :, 0], scores[:, :, :, 1:], self.visibility(desc).float()


class Tracker(nn.Module):
    """One state per initial click. The immutable reference limits identity drift."""

    def __init__(self):
        super().__init__()
        self.encoder = VisualEncoder()
        self.register_buffer("coords", position_grid(56, 8))
        self.initializer = nn.Sequential(nn.Linear(64 + WIDTH + 32, WIDTH), nn.GELU(),
                                         nn.Linear(WIDTH, WIDTH), nn.LayerNorm(WIDTH))
        self.slots = nn.Parameter(torch.randn(1, SLOTS, WIDTH) * .1)
        self.memory = nn.ModuleList([MemoryBlock() for _ in range(2)])
        self.render = RenderingHead()

    def forward(self, rgb, clicks, carry=None, truncate=0):
        b, t = rgb.shape[:2]
        n = clicks.shape[1]
        fine, tokens = self.encoder(rgb.flatten(0, 1))
        vision = tokens.reshape(b, t, 196, WIDTH)
        if carry is None:
            local = sample(fine[::t], clicks)
            global_ref = sample(vision[:, 0].transpose(1, 2).reshape(b, WIDTH, 14, 14), clicks)
            location = sample(self.coords.expand(b, -1, -1, -1), clicks)
            reference = self.initializer(torch.cat([local, global_ref, location], dim=-1))
            state = torch.cat([reference.reshape(b * n, 1, WIDTH),
                               self.slots.expand(b * n, -1, -1)], dim=1)
        else:
            state, reference = carry
        kvs = [block.project(vision) for block in self.memory]
        history = []
        for step in range(t):
            if truncate and step and step % truncate == 0:
                state = state.detach()
            for block, kv in zip(self.memory, kvs):
                state = block(state, kv[step])
            history.append(state[:, 0].reshape(b, n, WIDTH))
        agents = torch.stack(history, dim=1)
        return self.render(fine, vision, agents, reference), (state, reference)
