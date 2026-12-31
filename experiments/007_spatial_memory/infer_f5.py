"""Frozen 007-F players. Cache only clean image features, then re-read each click."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from . import body_f as body, cases_f5 as cases
    from .network import sample
else:
    import body_f as body
    import cases_f5 as cases
    from network import sample

ARMS = body.ARMS[1:]
POLICIES = ("fixed", "self10", "oracle10", "self50", "oracle50")


class Vision:
    def __init__(self, net, data, seeds):
        images = []
        for i, seed in enumerate(seeds):
            with np.load(data / f"scene_{i:04d}.npz") as f:
                assert int(f["seed"]) == seed
                images.append(body.resize(f["rgb"]))
        self.net = net
        self.device = net.slots.device
        rgb = torch.as_tensor(np.stack(images), device=self.device)
        rgb = F.pad(rgb.float().permute(0, 3, 1, 2) / 127.5 - 1., (0, 0, 49, 49), value=-1)
        self.fine, self.tokens = [torch.cat(x, 0) for x in zip(*(net.encoder(b) for b in rgb.split(32)))]

    def begin(self, player, ids, click):
        parts = []
        for rows, start in zip(ids.split(256), click.split(256)):
            tokens = self.tokens[rows]
            q = (start[:, None] + .5) * .35 - .5
            q[..., 1] += 49.
            local = sample(self.fine[rows], q)
            coarse = sample(tokens.transpose(1, 2).reshape(-1, 192, 14, 14), q)
            grid = sample(self.net.coords.expand(len(rows), -1, -1, -1), q)
            ref = self.net.initializer(torch.cat([local, coarse, grid], -1))
            parts.append(player.begin(tokens, ref, start))
        return tuple(None if group[0] is None else torch.cat(group) for group in zip(*parts))


def fixed(vision, model, ids, click, commands):
    outputs = []
    for rows, pos, actions in zip(ids.split(512), click.split(512), commands.split(512)):
        ctx = vision.begin(model, rows, pos)
        result = model.rollout(ctx, pos, actions)[0]
        outputs.append(result)
    return torch.cat(outputs)


def resets(vision, model, ids, click, commands, policy, oracle=None):
    """Reset after logging each raw prediction. Oracle has no say in trigger timing."""
    if policy not in ("self10", "self50"):
        raise ValueError(policy)
    anchor = click.clone()
    ctx = vision.begin(model, ids, anchor)
    state = model.initial(anchor)
    traveled = torch.zeros_like(anchor[:, 0])
    trajectory, events = [click], [torch.zeros_like(traveled, dtype=torch.bool)]
    for t, action in enumerate(commands.unbind(1), 1):
        pred, _, state = model.rollout(ctx, anchor, action[:, None], state)
        point = pred[:, 0].clone()
        trajectory.append(point)
        traveled += action.norm(dim=-1)
        trigger = (traveled >= 10. - 1e-5 if policy == "self10" else
                   (point - anchor).norm(dim=1) >= 50.)
        if oracle is not None:
            # For this diagnostic the autonomous schedule is held fixed, including at turns.
            trigger = oracle[1][:, t]
        if t == commands.size(1):
            trigger = torch.zeros_like(trigger)
        events.append(trigger)
        selected = torch.nonzero(trigger).flatten()
        if not len(selected):
            continue
        new = point[selected] if oracle is None else oracle[0][selected, t-1]
        traveled[selected] = 0
        anchor[selected] = new
        next_ctx = vision.begin(model, ids[selected], new)
        for buf, part in zip(ctx, next_ctx):
            if buf is not None:
                buf[selected] = part
        # Restore every stream, including the previous velocity for F3 and F4.
        for buf, part in zip(state, model.initial(new)):
            buf[selected] = part
    return torch.stack(trajectory, dim=1), torch.stack(events, dim=1)


def compare_resets(vision, model, ids, click, commands, truth):
    base = torch.cat([click[:, None], fixed(vision, model, ids, click, commands)], 1)
    pred, events = [base], [torch.zeros_like(base[..., 0], dtype=torch.bool)]
    for mode in ("self10", "self50"):
        attempt, schedule = resets(vision, model, ids, click, commands, mode)
        corrected, mirror = resets(vision, model, ids, click, commands, mode, (truth, schedule))
        if not torch.equal(schedule, mirror):
            raise ValueError("Mismatched oracle schedule")
        pred.extend([attempt, corrected])
        events.extend([schedule, mirror])
    pred = torch.stack(pred, 1)
    err = (pred[:, :, 1:] - truth[:, None]).norm(dim=-1)
    return err, pred, torch.stack(events, 1)


def hashes(folder):
    return {p.name: body.digest(p) for p in [body.C_PATH, folder / "locked.json",
                                           *(folder / f"{a}.pt" for a in ARMS)]}


@torch.inference_mode()
def run(data, out, source):
    torch.set_num_threads(1)
    before = hashes(source)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = body.source(device)
    models = [body.restore(net, source, a).requires_grad_(False) for a in ARMS]
    with np.load(out / "cases.npz") as f:
        tables = dict(f)
    vision = Vision(net, data, tables["seed"])
    start = perf_counter()
    trials, archive = {}, {}
    for name in ("reset", "grid", "dist", "pixels", "path"):
        shape, rows, xy, a, target = cases.sequence(tables, name)
        if not (np.isfinite(xy).all() and np.isfinite(a).all()):
            raise ValueError(f"Missing trial in {name}")
        ids, click, commands, truth = [torch.as_tensor(v, device=device) for v in (rows, xy, a, target)]
        errors, predictions, triggered = [], [], []
        for arm, model in zip(ARMS, models):
            if name == "reset":
                err, pred, events = compare_resets(vision, model, ids, click, commands, truth)
                triggered.append(events.cpu().numpy().reshape(*shape, 5, 161))
                predictions.append(pred.cpu().numpy().reshape(*shape, 5, 161, 2))
                error = err.cpu().numpy().reshape(*shape, 5, 160)
            else:
                end = fixed(vision, model, ids, click, commands)[:, -1]
                predictions.append(end.cpu().numpy().reshape(*shape, 2))
                error = (end - truth[:, -1]).norm(dim=-1).cpu().numpy().reshape(shape)
                if name == "grid":
                    error = error.reshape(*shape[:2], 3, 3)
            if not np.isfinite(error).all():
                raise ValueError(f"Nonfinite {arm} {name}")
            errors.append(error)
            print(name, arm, f"elapsed {perf_counter()-start:.1f}s", flush=True)
        trials[name] = np.stack(errors)
        if name == "reset":
            actual = np.concatenate([xy[:, None], target], 1).reshape(*shape, 161, 2)
            np.savez_compressed(out / "reset.npz", truth=actual, pred=np.stack(predictions),
                                events=np.stack(triggered), policies=POLICIES)
        else:
            archive[name] = np.stack(predictions)
            archive[name + "_click"] = xy.reshape(*shape, 2)
            archive[name + "_truth"] = target[:, -1].reshape(*shape, 2)
    np.savez_compressed(out / "endpoints.npz", **archive)
    np.savez_compressed(out / "trials.npz", **trials)
    after = hashes(source)
    if after != before:
        raise RuntimeError("The source changed")
    (out / "frozen.json").write_text(json.dumps(dict(device=device, before=before, after=after,
                                                    arms=ARMS, policies=POLICIES), indent=2))
    print("Frozen inference complete", device, "source files unchanged")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=cases.OUT)
    parser.add_argument("--data", type=Path, default=cases.DATA)
    parser.add_argument("--source", type=Path, default=body.OUT)
    args = parser.parse_args()
    run(args.data, args.out, args.source)
