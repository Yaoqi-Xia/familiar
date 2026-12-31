# Running Familiar

Use a fresh checkout. The recorded replay and the numerical audit work without training archives or weights. A separate route below runs the released spatial tracker on new synthetic frames.

## Recorded replay

Install Godot 4.7 with the GL Compatibility renderer. In the project manager, import `godot/project.godot`, open `showcase/replay.tscn` and press **F6**. The main scene (F5) waits for the Python runtime. Alternatively, from the repository root run the following command with Godot on PATH.

```sh
godot --path godot res://showcase/replay.tscn
```

Use Space to pause, the arrow keys to step, T to inspect the estimate and M to switch methods. [Replay provenance and controls](../godot/showcase/README.md)

## Run the learned tracker

The tested configuration uses Windows 11, Python 3.12, an RTX 4060 Laptop GPU, CUDA PyTorch, OpenCV, NumPy and MuJoCo. The full tracker needs CUDA. MuJoCo needs a working OpenGL context even when Godot is disabled. An integrated GPU or a CPU-only PyTorch wheel cannot run this tracker.

1. Activate a fresh Python environment. Install a CUDA build of [PyTorch](https://pytorch.org/get-started/locally/) compatible with your driver, then run `python -m pip install -r requirements.txt`. The [dependency list](../requirements.txt) gives lower bounds for setup. The tested versions are below.
2. Download [familiar-007-n.zip](https://github.com/Yaoqi-Xia/familiar/releases/download/v0.1.0/familiar-007-n.zip) into the repository root. Check its SHA-256 against the release record, then extract it there. The archive includes the `runs/007_spatial_memory/` prefix. Keep separate runs for retraining.
3. Set `FAMILIAR_GODOT` to the executable (not the enclosing folder) or put `godot` or `godot4` on PATH. A headless run skips this step.

```powershell
Get-FileHash .\familiar-007-n.zip -Algorithm SHA256
python -m zipfile -e familiar-007-n.zip .
python -c "import torch; print(torch.cuda.is_available())"

# New frames rendered by MuJoCo. No camera, no display.
python -B -s -m runtime.main --mode demo --scene 0 --no-display --seconds 4

# Same pipeline with an interactive Godot view.
python -B -s -m runtime.main --mode demo --scene 0
```

A successful run logs a placement, a nonzero frame count and a completed session. The default simulation without `--scene` uses a historical archive outside the release, so keep the scene argument. The Windows shortcut `run_007_demo_n.cmd` supplies it. Set `FAMILIAR_PYTHON` if the desired interpreter is outside PATH.

### Optional camera session

Only run the next command if you want to open a local camera. The default device is an Arducam 8MP USB Camera. To use a different DirectShow camera, pass its exact device name with `--camera`. Capture expects 1280 × 720 MJPG. Frame timing depends on the camera and driver.

```powershell
python -B -s -m runtime.main --mode live --camera "Arducam 8MP USB Camera"
```

Click a textured, flat desk location, keep it in view and press **F** to explore, **H** to return or **WASD** to steer. Press **Q** to exit. See [operator notes](../experiments/007_spatial_memory/007-N.md). The viewer receives frames locally. The live run saves numeric logs under `runs/`, with camera image capture to disk disabled. Motion is scripted. This basic mode does not detect obstacles.

## Optional research paths

- The N archive contains five simulation-trained checkpoints (C, E3, F1, F2 and H3) and two selection records. The original H3 loader checks the source file digests, including the two checkpoints used only for provenance in the basic tracker.
- [familiar-007-pq.zip](https://github.com/Yaoqi-Xia/familiar/releases/download/v0.1.0/familiar-007-pq.zip) adds P-B and two seeds each for Q-C and Q-E. Extract it in the same checkout. These are Familiar predictors trained on synthetic trajectories. Geometry features came from externally pretrained MoGe-2 Small. The files do not contain MoGe weights.
- The P/Q viewers also need the N bundle, a dedicated Windows geometry environment at `.conda/familiar/python.exe`, [MoGe source](https://github.com/microsoft/MoGe/tree/085eb036a49278290eb3d00e8d0d7b53b0fce8dc) under `third_party/MoGe` with its dependencies and the [original model](https://huggingface.co/microsoft/moge-2-vits-normal) at `models/moge-2-vits-normal/model.pt`. See the [geometry setup](../experiments/007_spatial_memory/007-L.md), [worker](../runtime/geometry.py) and [Q protocol](../experiments/007_spatial_memory/007-Q.md). After setup, the simulated Q viewer uses `python -B -s -m runtime.main --mode demo --world-q`. Its outputs are advisory.
- For a small from-scratch simulation, use [the 007-A pilot](../experiments/007_spatial_memory/README.md#007-a-procedure). The historical training and evaluation scripts reference additional split archives, locked checkpoints or derived caches. Some validations require regenerating earlier stages. The release does not include all of those dependencies. The larger H split alone occupied about 144 GB.

## Release checks

The following checks cover different parts of the project. Run them from the repository root.

```sh
python evidence/verify.py
python -B -s -m unittest discover -s tests
godot --headless --path godot --fixed-fps 15 --quit-after 190 res://showcase/replay.tscn
```

On December 31, 2026, the release copy passed the numerical checks and **124 tests** with the Godot executable configured. Without Godot some integration tests are skipped. The test suite exercises frame transport, placement, synthetic geometry, route scoring and model interfaces. It does not measure camera quality. The recorded replay completed a full headless loop and was rendered for the README. The standalone simulation with N weights completed a four-second run on scene 0 with 60 frames, 58 good and 2 fair tracking states. This smoke test uses a synthetic plane and excludes display and camera timing. The five P/Q checkpoints loaded into the matching models on CPU. No new camera trial or end-to-end P/Q deployment was performed for this release.

Tested with Godot 4.7.2, Python 3.12.15, PyTorch 2.14.1+cu126, MuJoCo 3.16.0, NumPy 2.5.4, OpenCV 5.0.0 and Pillow 13.0.0. The files under [evidence](../evidence/README.md) suffice for the arithmetic check with standard Python.

| Archive | SHA-256 |
| --- | --- |
| familiar-007-n.zip | `9b39a6e470d0392ddf677e69d648a7e2f2c1ebc9c97402edb5bdce5cfbd7b0f2` |
| familiar-007-pq.zip | `76a6bbb8f81a46207e8005ec66e2c5e970122101483cd7d1a75d10687b6dc27f` |
