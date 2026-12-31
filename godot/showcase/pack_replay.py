"""Rebuild the small 007-N preview from the original simulation archives, if available."""
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np


def main(root):
    runs = root / "runs/007_spatial_memory"
    session = runs / "live_n/20261228_122027_008033"
    source = json.loads((session / "results.json").read_text())["summary"]["source"]
    assert source == {"source": "sim", "clip": 4, "route": "r8"}
    rows = [json.loads(line) for line in (session / "frames.jsonl").read_text().splitlines()]
    assert len(rows) == 180
    with np.load(runs / "data_h/long/group_0004.npz") as clip:
        rgb = clip["rgb"][:len(rows)]
    with np.load(runs / "smooth_m6/routes/r8/group_0004.npz") as route:
        np.testing.assert_allclose(route["target"][:len(rows)], [r["label"] for r in rows])
    with np.load(runs / "smooth_m6/pred/r8/group_0004.npz") as pred:
        np.testing.assert_allclose(pred["D"][:len(rows)], [r["D"] for r in rows], atol=0.001)
    path = Path(__file__).with_name("desk.zip")
    keys = ("id", "D", "W", "A", "label", "size", "heading", "speed", "state")
    with zipfile.ZipFile(path, "w") as pack:
        data = []
        for i, row in enumerate(rows):
            assert row["frame_id"] == i + 1 and row["label_source"] == "sim"
            assert row["visible"] and row["mode"] == "replay"
            data.append({k: row[k] for k in keys})
            ok, encoded = cv2.imencode(".jpg", rgb[i, :, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 72])
            if not ok:
                raise ValueError(i)
            pack.writestr(zipfile.ZipInfo(f"{i:03d}.jpg"), encoded.tobytes())
        pack.writestr(zipfile.ZipInfo("poses.json"), json.dumps(data, allow_nan=False))
    print(f"Packed {len(rows)} samples, {path.stat().st_size} bytes")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
