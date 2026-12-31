# Familiar

**Can a virtual fox keep its paws on the same patch of desk while the camera moves?**

Familiar is a first-person, single-camera research prototype. Click a spot to place the fox. It can take short walks, pause to look around and return to its starting point. The camera and fox move independently. The tracker sees the desk before Godot draws the character.

[Run the replay](godot/showcase/README.md) · [Check the numbers](evidence/README.md) · [Run inference](docs/running.md) · [Experiment notebook](experiments/007_spatial_memory/README.md) · [Checkpoints](https://github.com/Yaoqi-Xia/familiar/releases/tag/v0.1.0)

![A Godot fox follows a recorded desk trajectory as the viewpoint changes. The top-right readout compares the estimated foot position with the simulator label.](docs/media/replay.webp)

*Simulation, 12 seconds. Godot animates the fox over recorded MuJoCo frames. The tracker originally processed clean RGB at 640 × 360. [Still image](docs/media/desk.png) · [Perspective experiment](docs/media/perspective.png)*

## Try it

From a clone of this repository, either command runs independently. Neither opens the camera or downloads anything.

```sh
# Godot 4.7. Pause with Space, reveal the target with T, compare trackers with M.
godot --path godot res://showcase/replay.tscn

# Python 3.9+ and the standard library. Check the saved measurements.
python evidence/verify.py
```

Pause on a frame and switch between adjacent tracking, hard switching and gradual correction. The fox moves between estimates while the simulator target stays fixed. The replay uses 180 recorded samples. To run the tracker on **new** images, see [setup and checkpoints](docs/running.md).

## Results

| Question | Comparison | Observation |
| --- | --- | --- |
| [Can the pet leave its initial landmark?](experiments/007_spatial_memory/007-H.md) | Fixed-anchor G3 vs. local registration and recurrent correction H3, 256 held-out synthetic clips | Mean contact error **30.27 → 14.32 px** across 24,576 steps at 640 × 360. When the original anchor left the image, H3 still missed by 43.87 px on average. |
| [Can we correct drift without a visible snap?](experiments/007_spatial_memory/007-M6.md) | Direct switching vs. retained, bounded correction on 33 long simulations with the origin in view | Mean error **6.19 → 4.31 px**. Steps with displacement error over 20 px fell from **103 to 0** across 34,650 steps. Some new routes still had jumps. |
| [Does the camera work with Godot?](experiments/007_spatial_memory/007-N.md) | Two 60 s routes with 720p Arducam input on an RTX 4060 Laptop GPU | **16.65 processed FPS** in both runs. Godot acknowledged all **2,262** submissions including preview, with zero frame-ID mismatches. P95 from camera read completion to submission acknowledgement was under 29 ms in each run. |
| [Does predicting future features help navigation?](experiments/007_spatial_memory/007-Q.md) | Two paired seeds, 546 first obstacle encounters per seed | Recall was **43.7%** with local feature prediction and **62.3%** without its loss and feedback. The live viewer only displays predictions. |

[Localization chart](docs/media/localization.png) · [Tracking comparison](docs/media/comparison.png) · [New camera tests](docs/media/stability.png) · [Camera risk trace](docs/media/cup-scores.png)

**What the numbers mean.** The H result compares complete systems. H2 without the recurrent module already reached 14.69 px, and its paired difference from H3 was inconclusive. The live tracker uses an H3 calibration head, sparse optical flow and M6-D corrections. The recurrent correction is a separate experiment. Real-camera timing excludes exposure and screen scanout. Six manual checks on one desk under viewpoint changes averaged 10.14 px against an 8 px target. The walking trials had no independent physical position labels.

## How it works

- **Observation.** [MuJoCo](experiments/007_spatial_memory/scene_h.py) provides RGB, contact targets and ground truth for simulation. During operation the only external sensor is a monocular RGB camera. A placement click and executed commands specify the pet's initial state and motion.
- **Localization.** [Local registration](experiments/007_spatial_memory/tracks_h.py) estimates desk motion from sparse correspondences. [M6-D](experiments/007_spatial_memory/smooth_m6.py) checks two consecutive matches to the first view, keeps the last confirmed transform through gaps and caps each correction at 1.25 px. The cap applies only to the correction.
- **Behavior and rendering.** [Python](runtime/main.py) coordinates [scripted movement](runtime/behavior.py), tracking and [frame transport](runtime/transport.py). Godot receives RGB and pose together over loopback TCP. The [original 3D fox](godot/scripts/pet.gd) walks, blinks, looks around and moves its tail. The displayed fox never becomes visual feedback to the tracker.
- **Prediction.** [An experimental model](runtime/world_q.py) evaluates candidate turns and translations using local visual features, geometry and a recurrent state. Its 250 fresh updates ran at **4.17 Hz** in a separate 60 s camera trial. A change in the risk score is insufficient evidence of reliable avoidance.

![Three simulated routes showing the fox reaching a goal, colliding with an obstacle or stopping short.](docs/media/routes.png)

*Fixed-obstacle subset, 32 simulated scenes. Across all 224 reachable goals, Q-C arrived safely 75 times without the geometry guard and 22 times with it. The controller frequently stalled. Reliable autonomous navigation remains open.*

## Project log

| Stage | What to read |
| --- | --- |
| Dec 26–27, 2026 | [Camera simulation and training](experiments/007_spatial_memory/README.md), [memory ablation](experiments/007_spatial_memory/007-D.md) and [motion history](experiments/007_spatial_memory/007-F.md) |
| Dec 28 | [Agent and environment memory](experiments/007_spatial_memory/007-H.md), [multi-point stabilization](experiments/007_spatial_memory/007-M6.md), [live integration](experiments/007_spatial_memory/007-N.md) and [walkability](experiments/007_spatial_memory/007-O.md) |
| Dec 29 | [Perspective rendering](experiments/007_spatial_memory/007-O6.md), [action prediction](experiments/007_spatial_memory/007-P.md) and [first-person prediction](experiments/007_spatial_memory/007-Q.md) |
| Dec 31 | Public snapshot of experiment 007. Verified the numerical extracts, offline tests, standalone Godot replay and procedural inference. [Verification details](docs/running.md#release-checks) |

## Scope and dependencies

This snapshot includes the 007 research source, the runtime, original character, tests, experiment notes and selected numerical extracts. Two earlier baseline folders contain only the helpers used by experiment 007. Large training archives, private recordings, third-party source and external model weights are excluded. References marked “local archive” in the notebook describe files held outside this repository.

Models developed here were trained on simulation. The optional geometry branches use externally pretrained [MoGe-2](https://github.com/microsoft/MoGe). A separate calibration comparison uses [GeoCalib](https://github.com/cvg/GeoCalib). The basic tracker and recorded replay do not require those weights. Other tools include [MuJoCo](https://github.com/google-deepmind/mujoco), [PyTorch](https://pytorch.org/), [OpenCV](https://opencv.org/) and [Godot](https://godotengine.org/).

[Research direction](docs/core-technical-direction.md) distinguishes goals from results. Transfer to unfamiliar desks, long occlusions, goal-directed action learning and deployment on edge hardware remain open.
