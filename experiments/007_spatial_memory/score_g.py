"""Independent post-lock scoring and causal interventions for the paired motion study."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

if __package__:
    from . import body_f, cache_g, joint_g, landmarks_g
    from .vision_g import SIZES, OUT, ARMS, prepare
else:
    import body_f, cache_g, joint_g, landmarks_g
    from vision_g import SIZES, OUT, ARMS, prepare

NAMES = (*ARMS, "Multi")


def norm(a):
    return np.linalg.norm(a, axis=-1)


def read(out, split):
    cache_g.check_lock(out)
    records = []
    for i in range(SIZES[split]):
        file = cache_g.row(cache_g.folder(out, split), i)
        with np.load(file) as row:
            if int(row["seed"]) != {"val":881000,"test":882000,"long":883000}[split]+i:
                raise ValueError(file)
            records.append(dict(row))
    return {k: np.stack([r[k] for r in records]) for k in records[0]}


def metrics(x, y):
    error = x-y
    d = norm(error[:, 1:])
    step = norm(np.diff(error, axis=1))
    predicted, true = np.diff(x, axis=1), np.diff(y, axis=1)
    active = norm(true) >= 1.
    cosine = (predicted*true).sum(-1) / np.maximum(1.e-9, norm(true)*norm(predicted))
    return dict(mean=float(d.mean()), median=float(np.median(d)), p95=float(np.percentile(d,95)),
                step=float(step.mean()), step95=float(np.percentile(step,95)),
                angle45=float((cosine[active] >= 2**-.5).mean()) if active.any() else None,
                active=int(active.sum()), within5=float((d < 5.).mean()), end=float(d[:, -1].mean()),
                maximum=float(d.max()))


def split_mean(d, key):
    return {str(label): float(d[key == label].mean()) for label in np.unique(key)}


def confidence_metrics(p, gt):
    good = gt < 5
    groups = []
    for i in range(5):
        mask = (p >= i*.2) & (p < (i+1)*.2 if i < 4 else p <= 1)
        if mask.any():
            groups.append(dict(n=int(mask.sum()), predicted=float(p[mask].mean()),
                               observed=float(good[mask].mean())))
    return dict(brier=float(((p-good)**2).mean()), bins=groups)


def summarize(pred, data, conf=None):
    truth = data["xy"]
    s = {kind: metrics(pred[:, i], truth[:, i]) for i,kind in enumerate("ABCD")}
    error = norm(pred[:, 3, 1:] - truth[:, 3, 1:])
    s["special"] = split_mean(error, data["special"])
    s["camera"] = split_mean(error, data["camera"])
    s["surface"] = split_mean(error, data["surface"])
    s["kind"] = split_mean(error, data["kind"])
    s["relative"] = metrics(pred[:, 3]-pred[:, 1], truth[:, 3]-truth[:, 1])
    s["camera_body_interaction"] = float(norm((pred[:, 3]-pred[:, 1]-pred[:, 2]+pred[:, 0]
                                             - truth[:, 3]+truth[:, 1]+truth[:, 2]-truth[:, 0])[:, 1:]).mean())
    for name in ("cancel","loop","hold","opposite","aligned"):
        ids = data["special"] == name
        s[name] = metrics(pred[ids, 3], truth[ids, 3])
        s[name]["n"] = int(ids.sum())
    hold = data["special"] == "hold"
    last = np.where(norm(data["actions"][hold]) > 0, np.arange(error.shape[1])+1, 0).max(1)
    stationary = np.arange(error.shape[1]) >= last[:, None]
    s["stopped_mean"] = float(error[hold][stationary].mean())
    s["stopped_n"] = int(stationary.sum())
    s["far_n"] = int((norm(truth[:, 3, 1:] - truth[:, 1, 1:]) >= 150).sum())
    for threshold in (100,150):
        far = norm(truth[:, 3, 1:] - truth[:, 1, 1:]) >= threshold
        s["over"+str(threshold)] = float(error[far].mean()) if far.any() else None
    if conf is not None:
        s["confidence"] = confidence_metrics(conf[:, 3, 1:], error)
    return s


def paired(x, y, truth):
    dx = norm(x[:, 3, 1:]-truth[:, 3, 1:]).mean(1)
    dy = norm(y[:, 3, 1:]-truth[:, 3, 1:]).mean(1)
    diff = dx-dy
    ids = np.random.default_rng(73007).integers(len(diff), size=(10000,len(diff)))
    return dict(delta=float(diff.mean()), ci95=np.percentile(diff[ids].mean(1),[2.5,97.5]).tolist())


def run_conditions(model, features, slots, actions):
    # Video paths B and D. A and C repeat the same first view exactly.
    init = features[:, :1]
    static = init.expand_as(features)
    cases = torch.cat([static, features, static, features])
    commands = torch.cat([torch.zeros_like(actions).repeat(2,1,1), actions.repeat(2,1,1)])
    pred, confidence, _ = model(cases, slots.repeat(4,1,1), commands)
    pred = torch.cat([cases[:,:1,:2], pred], 1)
    pred = torch.stack(pred.chunk(4), 1).cpu().numpy()
    if confidence is not None:
        c = torch.cat([torch.ones_like(confidence[:,:1]), confidence.sigmoid()], 1)
        c = torch.stack(c.chunk(4), 1).cpu().numpy()
    else:
        c = None
    return pred, c


def interventions(model, features, slots, actions, truth):
    table, paths = {}, {}
    rng = np.random.default_rng(7073)
    order = torch.tensor(np.stack([rng.permutation(actions.shape[1]) for _ in actions]), device=actions.device)
    shuffled = actions.gather(1, order[..., None].expand_as(actions))
    for case in ("first_view","no_history","no_motion_memory","shuffle","oracle_anchor","no_anchor_tracking",
                 "swap_view_features"):
        cmd = shuffled if case == "shuffle" else actions
        scene = features
        if case == "swap_view_features":
            scene = features.clone()
            scene[:, 1:, 4:] = features[:, 1:, 4:].roll(len(features)//2, 0)
        replace = (torch.as_tensor(truth[:,1,1:], device=actions.device) if case == "oracle_anchor" else None)
        out = model(scene, slots, cmd, intervention=case, oracle_anchor=replace)[0].cpu().numpy()
        if case == "no_anchor_tracking":
            out += (features[:, :1, :2] - features[:, 1:, :2]).cpu().numpy()
        paths[case] = out
        table[case] = float(norm(out - truth[:, 3, 1:]).mean())
    return table, paths


def gates(short, long, base_fixed):
    main = short["D"]
    return dict(mean=main["mean"]<5, median=main["median"]<3, p95=main["p95"]<15,
                step=main["step"]<1, direction=main["angle45"]>.95, loop=short["loop"]["end"]<5,
                still=short["A"]["step"]<.5, fixed=short["C"]["mean"]<=base_fixed+.5,
                long=long["D"]["mean"]<8)


@torch.inference_mode()
def evaluate(out):
    prepare()
    lock = cache_g.check_lock(out)
    base = body_f.restore(body_f.source("cpu"), body_f.OUT, "F2").requires_grad_(False)
    models = {a: joint_g.restore(a, base, out, "cuda") for a in ARMS}
    report = dict(winner=lock["winner"], interventions={}, contrasts={}, support={}, cases={})
    for name in ("test","long"):
        data = read(out, name)
        truth = data["xy"]
        report["cases"][name] = {k: {str(v): int((data[k] == v).sum()) for v in np.unique(data[k])}
                                 for k in ("special","camera","kind","surface")}
        arrays = {k: torch.from_numpy(data[k]).cuda() for k in ("F1","F2","actions","slots")}
        slots, actions = arrays["slots"], arrays["actions"]
        preds, confidences = {}, {}
        report[name] = {}
        for arm, net in models.items():
            features = arrays["F1" if arm=="G2" else "F2"]
            pred, conf = run_conditions(net, features, slots, actions)
            if not np.isfinite(pred).all():
                raise ValueError(arm)
            preds[arm] = pred
            if conf is not None:
                confidences[arm+"_conf"] = conf
        single = preds["G3"]
        offset = single[:,2] - single[:,0]
        multi, center, gain = landmarks_g.warp(data["points"],data["gates"],offset,single[:,3])
        preds["Multi"] = single.copy()
        preds["Multi"][:,1] = center
        preds["Multi"][:,3] = multi
        report["support"][name] = dict(accepted=float((gain[:,1:] > 0).mean()), mean_gain=float(gain[:,1:].mean()))
        for arm, pred in preds.items():
            value = summarize(pred, data, confidences.get(arm+"_conf"))
            report[name][arm] = value
            print(name, arm, "mean A-D", [round(value[k]["mean"],3) for k in "ABCD"],
                  "D p95/step/direction", [round(value["D"][k],3) for k in ("p95","step","angle45")])
        if name == "test":
            for arm in ARMS[2:]:
                net = models[arm]
                feats = arrays["F1" if arm == "G2" else "F2"]
                values, paths = interventions(net, feats, slots, actions, truth)
                report["interventions"][arm] = values
                if arm == "G3":
                    branch = {case:split_mean(norm(v - truth[:,3,1:]), data["camera"])
                              for case,v in paths.items()}
                    report["per_camera"] = branch
                    np.savez_compressed(out/"interventions.npz", **paths)
                    print("G3 interventions", values)
        report["contrasts"][name] = {a+"-"+b: paired(preds[a],preds[b],truth)
                                     for a,b in (("G3","G1"),("G3","G2"),("G4","G3"),("Multi","G3"))}
        np.savez_compressed(out / (name+".npz"), **preds, **confidences, gain=gain)
    report["passed"] = {a:gates(report["test"][a], report["long"][a], report["test"]["G1"]["C"]["mean"])
                        for a in NAMES}
    (out/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("Gates",report["passed"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    evaluate(p.parse_args().out)
