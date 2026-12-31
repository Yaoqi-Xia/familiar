"""007-C optimization primitives. Uses the unchanged 007-B tracker and losses."""

import math
from time import perf_counter

import numpy as np
import torch


def learning_rate(update, total=768, floor=0.):
    """One-based update number. The default reproduces the original 007-C schedule."""
    ramp = round(.05 * total)
    factor = update / ramp if update <= ramp else .5 + .5 * math.cos(
        math.pi * (update - ramp) / (total - ramp))
    return floor + (3e-4 - floor) * factor


class TrainGraph:
    """A fixed-shape microbatch graph. Each replay adds to persistent gradients."""

    def __init__(self, model, objective, optimizer, sample, truncate):
        self.model, self.optimizer = model, optimizer
        self.buffers = tuple(x.clone() for x in sample)
        images, positions, labels = self.buffers
        self.micro = len(images)

        def forward_backward():
            # A state is initialized once per clip, never from intermediate annotations.
            with torch.autocast("cuda", dtype=torch.bfloat16):
                values, _ = model(images, positions[:, 0].clone(), truncate=truncate)
            loss = objective(values, positions, labels)
            (loss * (self.micro / 8)).backward()
            with torch.no_grad():
                predicted, _ = objective.decode(values)
                error = (predicted[:, 1:] - positions[:, 1:]).norm(dim=-1)
                mask = labels[:, 1:] == 0
                return torch.stack((loss.detach(), error.masked_fill(~mask, 0).sum(), mask.sum()))

        model.train()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                optimizer.zero_grad(set_to_none=False)
                forward_backward()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        optimizer.zero_grad(set_to_none=False)
        with torch.cuda.graph(self.graph):
            self.stats = forward_backward()

    def epoch(self, data, indices, epoch, seed, stage, *, epochs=12, floor=0., verbose=True):
        self.model.train()
        rng = np.random.default_rng([seed, epoch, 2])
        stats = torch.zeros(3, device="cuda")
        start = perf_counter()
        for step, ids in enumerate(indices.reshape(64, 8), 1):
            self.optimizer.zero_grad(set_to_none=False)
            for sub in ids.reshape(-1, self.micro):
                sample = data.batch(sub, rng, stage)
                for buf, x in zip(self.buffers, sample):
                    buf.copy_(x)
                self.graph.replay()
                stats += self.stats
            lr = learning_rate((epoch - 1) * 64 + step, 64 * epochs, floor)
            self.optimizer.param_groups[0]["lr"] = lr
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
            self.optimizer.step()
            if step == 64 or (verbose and (step == 1 or step % 16 == 0)):
                loss, error, n = stats.tolist()
                if verbose:
                    print(f"Epoch {epoch:02d}/{epochs}   {step:02d}/64   loss {loss*self.micro/(step*8):.4f}"
                          f"   train error {error/n:.3f} px224   {perf_counter()-start:.1f}s", flush=True)
        return lr, loss * self.micro / 512, error / n


@torch.inference_mode()
def infer(model, objective, clips, streaming=False):
    """The first-frame query and current RGB are the only model inputs."""
    model.eval()
    results = []
    # Full-clip validation is causal. Final test carries memory one frame at a time.
    batch_size = 8 if streaming else 2
    for ids in np.arange(len(clips.kinds)).reshape(-1, batch_size):
        rgb, positions, _ = clips.batch(ids)
        clicks = positions[:, 0].clone()
        if streaming:
            carry, steps = None, []
            for t in range(48):
                output, carry = model(rgb[:, t:t+1], clicks, carry)
                steps.append(objective.decode(output))
            results.append(tuple(torch.cat(tensors, dim=1) for tensors in zip(*steps)))
        else:
            output, _ = model(rgb, clicks)
            results.append(objective.decode(output))
    xy, vis = (torch.cat(xs).cpu().numpy() for xs in zip(*results))
    xy[..., 1] -= 49
    return (xy + .5) / .35 - .5, vis
