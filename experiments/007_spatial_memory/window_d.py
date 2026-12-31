"""Truncate input history exactly, without periodic resets or future frames."""

import numpy as np
import torch


HORIZONS = (1, 2, 4, 8, 16)


def windows(model, rgb, clicks, lengths):
    """Use the processed frame-zero state, up to K preceding observations, then the current frame.

    The extra last branch carries every frame for a numerical control. Batch
    parallelism is over different suffixes of the same history, never time.
    """
    if min(lengths) < 0:
        raise ValueError("Invalid history length")
    b, n = clicks.shape[:2]
    initial_output, (first, reference) = model(rgb[:, :1], clicks)
    yield tuple(torch.stack([v] * (1+len(lengths))) for v in initial_output)
    # Axis zero stores histories of length 1, 2, ... and a full-length control.
    previous = first[None]
    for t in range(1, rgb.size(1)):
        count = min(t, max(lengths) + 1)
        state = torch.cat((first[None], previous[:count-1], previous[-1:]), dim=0)
        state = state.flatten(0, 1)
        fine, tokens = model.encoder(rgb[:, t])
        for block in model.memory:
            kv = block.project(tokens[:, None])[0]
            state = block(state, kv.repeat(1, count+1, 1, 1, 1))
        previous = state.view(count+1, b*n, *state.shape[1:])
        ids = [min(k, count-1) for k in lengths] + [count]
        # Rendering queries do not exchange information. Render them together.
        agent = previous[ids, :, 0].reshape(len(ids), b, n, -1)
        agent = agent.transpose(0, 1).reshape(b, 1, len(ids)*n, -1)
        output = model.render(fine, tokens, agent, reference.repeat(1, len(ids), 1))
        yield tuple(v.unflatten(2, (len(ids), n)).movedim(2, 0) for v in output)


@torch.inference_mode()
def predict_windows(model, objective, group, *, repeat=False):
    """Return coordinates in original pixels for all history lengths and both controls."""
    results = []
    lengths = (0, *HORIZONS)
    forward = repeated_current if repeat else windows
    for ids in np.arange(len(group.kinds)).reshape(-1, 8):
        rgb, position, _ = group.batch(ids)
        steps = []
        for logits, offsets, classes in forward(model, rgb, position[:, 0].clone(), lengths):
            values = tuple(t.flatten(0, 1) for t in (logits, offsets, classes))
            xy, vis = objective.decode(values)
            steps.append(tuple(v.unflatten(0, (-1, len(ids))) for v in (xy, vis)))
        results.append(tuple(torch.cat(xs, dim=2) for xs in zip(*steps)))
    xy, vis = (torch.cat(xs, dim=1).cpu().numpy() for xs in zip(*results))
    xy[..., 1] -= 49
    xy = (xy + .5) / .35 - .5
    names = (["first", *(f"copy{k}" for k in HORIZONS)] if repeat else
             ["first", *(f"last{k}" for k in HORIZONS), "full"])
    return dict(zip(names, zip(xy, vis), strict=True))


def repeated_current(model, rgb, clicks, lengths):
    """Match update count without real intermediate frames. Cache the current image features."""
    b, n = clicks.shape[:2]
    values, (first, reference) = model(rgb[:, :1], clicks)
    yield tuple(torch.stack([v] * len(lengths)) for v in values)
    for t in range(1, rgb.size(1)):
        fine, tokens = model.encoder(rgb[:, t])
        projected = [block.project(tokens[:, None])[0] for block in model.memory]
        state = first
        history = []
        for _ in range(min(t, max(lengths)+1)):
            for block, kv in zip(model.memory, projected):
                state = block(state, kv)
            history.append(state[:, 0])
        # Preserve the serial render batch shape to avoid rounding at tied peaks.
        out = [model.render(fine, tokens, history[min(k, t-1)].reshape(b, 1, n, -1), reference)
               for k in lengths]
        yield tuple(torch.stack(values) for values in zip(*out))
