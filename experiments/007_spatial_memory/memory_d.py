"""Interventions on state transfer between frames in a fixed 007-C tracker."""

import torch

from network import Tracker, WIDTH, sample


FROZEN = ("full", "agent_only", "slots_only", "first", "reset")


def prior(reference, slots):
    """Initial state BEFORE the very first image update. Keep the frame-zero descriptor."""
    agents = reference.reshape(-1, 1, WIDTH)
    return torch.cat((agents, slots.expand(len(agents), -1, -1)), dim=1)


def intervene(mode, previous, first, initial):
    """Choose what crosses a single frame boundary. Layers within a frame stay intact."""
    if mode == "full":
        return previous
    if mode == "agent_only":
        return torch.cat((previous[:, :1], first[:, 1:]), dim=1)
    if mode == "slots_only":
        return torch.cat((first[:, :1], previous[:, 1:]), dim=1)
    if mode == "first":
        return first
    if mode == "reset":
        return initial
    raise ValueError(mode)


class IndependentFrames(Tracker):
    """Shared parameters and frame-zero reference, with no recursive updates between frames.

    Folding time into batch is equivalent to feeding the original prior into
    both memory blocks on every frame. The reference still receives gradients
    from all frames. The last output state is discarded.
    """

    def forward(self, rgb, clicks, carry=None, truncate=0):
        if carry is not None:
            raise ValueError("Use the standard tracker with mode=reset for streamed evaluation")
        b, t = rgb.shape[:2]
        n = clicks.size(1)
        fine, tokens = self.encoder(rgb.flatten(0, 1))
        vision = tokens.reshape(b, t, 196, WIDTH)
        local = sample(fine[::t], clicks)
        global_ref = sample(vision[:, 0].transpose(1, 2).reshape(b, WIDTH, 14, 14), clicks)
        location = sample(self.coords.expand(b, -1, -1, -1), clicks)
        reference = self.initializer(torch.cat([local, global_ref, location], dim=-1))
        initial = prior(reference, self.slots)
        state = (initial.reshape(b, 1, n, -1, WIDTH).expand(-1, t, -1, -1, -1)
                 .flatten(0, 2))
        frames = vision.reshape(b*t, 1, 196, WIDTH)
        for block in self.memory:
            state = block(state, block.project(frames)[0])
        agents = state[:, 0].reshape(b, t, n, WIDTH)
        return self.render(fine, vision, agents, reference), None


def stream(model, rgb, clicks, mode):
    """Yield each original tracker output with the chosen inter-frame intervention."""
    if mode not in FROZEN:
        raise ValueError(mode)
    values, (first, reference) = model(rgb[:, :1], clicks)
    initial = prior(reference, model.slots)
    previous = first
    yield values
    for t in range(1, rgb.size(1)):
        state = intervene(mode, previous, first, initial)
        values, (previous, _) = model(rgb[:, t:t+1], clicks, (state, reference))
        yield values
