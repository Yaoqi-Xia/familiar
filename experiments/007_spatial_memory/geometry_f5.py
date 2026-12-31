"""007-F5.5 conditional geometry test with simulated metric correspondences.

Only sample_patch sees H. The estimator receives metric positions relative to
the patch center, calibrated reference pixels, and (for two oracle controls)
noise-free local slopes. No camera matrix, held-out query pixel or learned
weights enter an estimator. These diagnostics cannot establish RGB accuracy.
"""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2] / "runs" / "007_spatial_memory"
N_SCENES, DRAWS, SEED = 192, 16, 70505
CONDITIONS = ("clean", "iid1", "iid3", "iid5", "shared3")
LABELS = {
    "far": "Far anchor, shared slope",
    "near": "Near anchor, shared slope",
    "far_tangent": "Far anchor, local slope*",
    "near_tangent": "Near anchor, local slope*",
    "bilinear": "Four local references",
    "affine": "All nine, affine",
    "projective": "All nine, homography",
}


def geometry():
    """Metric 3 x 3 grid and 96 non-reference targets on a closed 80 cm walk."""
    x, y = np.meshgrid([-.18, 0., .18], [-.12, 0., .12])
    anchors = np.column_stack((x.ravel(), y.ravel()))
    corners = np.array([[-.12, -.08], [.12, -.08], [.12, .08], [-.12, .08]])
    walk = np.concatenate([np.linspace(a, b, n, endpoint=False) for a, b, n in
                           zip(corners, np.roll(corners, -1, axis=0), (28, 20, 28, 20))])
    return anchors, np.roll(walk, -1, axis=0)


def sample_patch(H, safe, seed, anchors, walk):
    """Simulator-only construction of calibration labels and scoring targets."""
    eps = .00025
    stencil = eps * np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
    probes = (anchors[:, None] + stencil).reshape(-1, 2)
    sites = np.vstack((anchors, walk, probes))
    rng = np.random.default_rng([SEED, seed, 0])
    for center in rng.uniform([-.40, -.30], [.40, .12], (512, 2)):
        p = (sites + center) @ H[:, :2].T + H[:, 2]
        if np.any(p[:, 2] <= 0):
            continue
        xy = p[:, :2] / p[:, 2:]
        x, y = np.rint(xy).astype(int).T
        if ((0 <= x) & (x < safe.shape[1]) & (0 <= y) & (y < safe.shape[0])).all() and safe[y, x].all():
            reference, truth, probes_px = np.split(xy, [len(anchors), len(anchors)+len(walk)])
            xp, xm, yp, ym = probes_px.reshape(-1, 4, 2).transpose(1, 0, 2)
            slope = np.stack((xp-xm, yp-ym), axis=1) / (2 * eps)
            return center, reference, truth, slope
    raise ValueError(f"Could not find a safe patch in scene {seed}")


def local_weights(anchors, walk):
    spacing = np.ptp(anchors, axis=0) / 2
    delta = np.abs((walk[:, None] - anchors) / spacing)
    weights = np.maximum(1 - delta, 0).prod(-1)
    if not np.allclose(weights.sum(1), 1.):
        raise ValueError("Queries must lie inside the metric grid")
    return weights


def fit_projection(anchors, walk, pixels):
    """Estimate a separate planar map per noisy draw by normalized linear least squares."""
    scale = np.ptp(anchors, axis=0) / 2
    q = np.column_stack((walk / scale, np.ones(len(walk))))
    a = np.column_stack((anchors / scale, np.ones(len(anchors))))
    pair = np.kron(np.eye(2), a)
    outputs = []
    for observation in pixels:
        origin = observation.mean(0)
        unit = np.sqrt(np.mean((observation - origin)**2))
        y = ((observation - origin) / unit).T.ravel()
        eq = np.column_stack([pair, -y[:, None] * np.tile(a[:, :2], (2, 1))])
        coefficients, _, rank, _ = np.linalg.lstsq(eq, y, rcond=None)
        if rank != 8:
            raise ValueError("Degenerate reference layout")
        mapped = q @ np.append(coefficients, 1.).reshape(3, 3).T
        if np.any(mapped[:, 2] <= 0):
            raise ValueError("Point on or beyond the fitted horizon")
        outputs.append(origin + unit * mapped[:, :2] / mapped[:, 2:])
    return np.stack(outputs)


def estimate(anchors, walk, pixels, slope):
    """All methods have the same targets, calibration samples and pixel perturbations."""
    delta = walk[:, None] - anchors
    distance = np.linalg.norm(delta, axis=2)
    fit = np.linalg.pinv(np.column_stack((anchors, np.ones(len(anchors))))) @ pixels
    result = {}
    for name, idx in (("near", distance.argmin(1)), ("far", distance.argmax(1))):
        # Only the intercept changes in the shared-slope control. The slope is
        # estimated from all nine references, never from a single correspondence.
        offset = walk - anchors[idx]
        result[name] = pixels[:, idx] + offset @ fit[:, :2]
        result[name+"_tangent"] = pixels[:, idx] + np.einsum("td,tdp->tp", offset, slope[idx])
    result["affine"] = np.column_stack((walk, np.ones(len(walk)))) @ fit
    result["bilinear"] = local_weights(anchors, walk) @ pixels
    result["projective"] = fit_projection(anchors, walk, pixels)
    return result


def observations(reference, seed):
    """Noise is fixed over a trajectory. Match normalized draws across noise levels."""
    rng = np.random.default_rng([SEED, seed, 1])
    noise = rng.normal(size=(DRAWS, *reference.shape))
    return dict(clean=reference[None], iid1=reference + noise, iid3=reference + 3*noise,
                iid5=reference + 5*noise, shared3=reference + 3*noise[:, :1])


def summary(error):
    """error has shape scene x draw x step x 2 in native pixels."""
    norm = np.linalg.norm(error, axis=-1)
    delta = np.linalg.norm(error - np.roll(error, 1, axis=-2), axis=-1)
    if not np.isfinite(norm).all():
        raise ValueError("A method produced invalid query points")
    return dict(n=norm.size, mean=float(norm.mean()), p95=float(np.percentile(norm, 95)),
                median=float(np.median(norm)), within5=float(np.mean(norm < 5.)),
                step_mean=float(delta.mean()), step_p95=float(np.percentile(delta, 95)),
                coverage=float(np.isfinite(norm).mean()))


def compare(errors):
    """Scene-level paired bootstrap, preserving all 96 steps and all noise draws."""
    scores = {k: np.linalg.norm(v, axis=-1).mean(axis=(1, 2)) for k, v in errors.items()}
    n = len(next(iter(scores.values())))
    rng = np.random.default_rng([SEED, 2])
    idx = rng.integers(0, n, (4000, n))
    results = {}
    for a, b in (("near", "far"), ("near_tangent", "far_tangent"),
                 ("bilinear", "near"), ("projective", "bilinear"), ("projective", "affine")):
        diff = scores[a] - scores[b]
        draws = diff[idx].mean(axis=1)
        results[a+"-"+b] = dict(mean=float(diff.mean()), ci95=np.percentile(draws, [2.5, 97.5]).tolist())
    return results


def evaluate(data, n=N_SCENES):
    anchors, walk = geometry()
    bank = {c: {key: [] for key in LABELS} for c in CONDITIONS}
    centers, seeds, rigs, samples = [], [], [], []
    for index in range(n):
        path = data / f"scene_{index:04d}.npz"
        with np.load(path) as scene:
            seed = int(scene["seed"])
            center, reference, truth, slope = sample_patch(scene["H"], scene["safe_mask"], seed, anchors, walk)
            rigs.append(str(scene["rig"]))
        if seed in seeds:
            raise ValueError(f"Duplicate scene seed {seed}")
        centers.append(center)
        seeds.append(seed)
        for condition, pixels in observations(reference, seed).items():
            predictions = estimate(anchors, walk, pixels, slope)
            for key, value in predictions.items():
                bank[condition][key].append(value - truth)
        samples.append((path, reference, truth))
    distances = np.linalg.norm(walk[:, None] - anchors, axis=-1)
    result = dict(scenes=n, seed=SEED, coverage=len(samples)/n, unique_queries=n*len(walk),
                  near_mean_cm=float(distances.min(1).mean()*100),
                  far_mean_cm=float(distances.max(1).mean()*100),
                  methods=LABELS, shared_slope="9-reference affine fit, reanchored at one selected reference.",
                  draws_per_noise=DRAWS, fixed=rigs.count("fixed"), varied=rigs.count("varied"),
                  calibration="Known metric grid and body offsets. Camera H only used for simulation.",
                  tangent="Noise-free 0.25 mm central differences supplied to tangent controls only.",
                  noise="Coordinate sigma in px, one draw per trajectory. shared3 shifts all references together.",
                  metric="Euclidean pixels. Within5 is a fraction. Step error includes closing the loop.",
                  grid_m=anchors.tolist(), walk_m=walk.tolist(), center_m=np.array(centers).tolist(),
                  scene_seeds=seeds, results={}, intervals={})
    for condition in CONDITIONS:
        group = {key: np.stack(values) for key, values in bank[condition].items()}
        result["results"][condition] = {key: summary(errors) for key, errors in group.items()}
        result["intervals"][condition] = compare(group)
    if result["results"]["clean"]["projective"]["p95"] > 1.e-6:
        raise ValueError("Planar calibration check failed")
    ranks = np.linalg.norm(bank["clean"]["bilinear"], axis=-1).mean(axis=(1, 2))
    example = int(np.argmin(abs(ranks - np.median(ranks))))
    result["example_scene"] = example
    return result, samples[example]

@lru_cache(None)
def _font(size, bold):
    for name in (("seguisb.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def plot(result, sample, path):
    navy, slate, blue, green = "#152d41", "#466176", "#20588d", "#096759"
    pale, line, paper = "#e4eef6", "#c7d3df", "#f5f8fb"
    page = Image.new("RGB", (1640, 1100), paper)
    d = ImageDraw.Draw(page)

    def text(x, y, value, size=21, color=navy, bold=False, align="lm"):
        d.text((x, y), value, color, _font(size, bold), align)

    text(44, 52, "Familiar    /    Local reference geometry", 38, bold=True)
    text(1596, 52, "007-F5.5    /    SIMULATOR ONLY", 22, green, True, "rm")
    text(44, 106, "Assumes known metric reference positions, their image locations and the body's desk displacement.", 23, slate)
    d.line((44, 143, 1596, 143), line, 2)
    source, reference, truth = sample
    with np.load(source) as archive:
        picture = Image.fromarray(archive["rgb"])
    paint = ImageDraw.Draw(picture)
    route = [tuple(pt) for pt in truth]
    for color, width in ((navy, 6), ("#39e5cd", 3)):
        paint.line(route + route[:1], fill=color, width=width, joint="curve")
    for x, y in reference:
        paint.ellipse((x-6, y-6, x+6, y+6), fill="#ffca41", outline=navy, width=2)
    page.paste(picture, (44, 171))
    text(48, 557, "Gold dots   /   9 anchors", 20, bold=True)
    text(345, 557, "Mint line   /   Held-out walk", 20, green, True)
    text(747, 195, "Same targets for every estimate", 29, bold=True)
    text(747, 250, f"{result['scenes']} desks   ×   96 steps     /     {result['unique_queries']:,} query sites", 23, slate)
    text(747, 292, "36 × 24 cm grid     /     24 × 16 cm inner rectangle", 23, slate)
    text(747, 334, "Far and near use the same fitted affine slope.", 22)
    text(747, 372, "* Local slope uses extra noise-free calibration probes.", 22)
    text(747, 410, "Four local references interpolate the surrounding cell.", 22)
    text(747, 448, "Both global fits use all nine references.", 22)
    text(747, 510, "Independent pixel noise varies by anchor.", 22, blue, True)
    text(747, 547, "A shared shift moves every anchor by the same amount.", 22, blue)
    d.line((44, 589, 1596, 589), line, 2)
    text(44, 622, "Method", 23, bold=True)
    text(44, 654, "Mean  /  P95 error in px", 20, slate)
    columns = ("Clean", "1 px", "3 px", "5 px", "3 px shared")
    for i, label in enumerate(columns):
        text(549+233*i, 637, label, 22, bold=True, align="mm")
    for j, (key, label) in enumerate(LABELS.items()):
        y = 695 + j*44
        d.rectangle((44, y-21, 1596, y+21), pale if key == "projective" else ("white" if j%2 == 0 else paper))
        text(53, y, label, 21, bold=key in ("bilinear", "projective"))
        for i, condition in enumerate(CONDITIONS):
            m = result["results"][condition][key]
            text(549+233*i, y, f"{m['mean']:.2f}   /   {m['p95']:.2f}", 21,
                 green if key == "projective" else navy, key == "projective", "mm")
    d.line((44, 1000, 1596, 1000), line, 2)
    text(44, 1030, f"Noise is Gaussian per axis, frozen during each walk. Each noisy case uses {DRAWS} draws per desk.", 20, slate)
    text(44, 1065, "The calibrated plane is a geometry check. Obtaining these correspondences from unmarked RGB remains open.", 20, slate)
    page.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data_f5")
    parser.add_argument("--out", type=Path, default=ROOT / "anchor_20261227")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report, sample = evaluate(args.data)
    plot(report, sample, args.out / "geometry.png")
    (args.out / "geometry.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    for key, label in LABELS.items():
        values = [report["results"][condition][key] for condition in CONDITIONS]
        print(label, [f"{metric['mean']:.3f} / {metric['p95']:.3f}" for metric in values])


if __name__ == "__main__":
    main()
