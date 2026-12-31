# Follow the fox through a recorded camera move

From the repository root, run the following with the Godot 4.7 executable on your path.

```sh
godot --path godot res://showcase/replay.tscn
```

Alternatively, open `godot/project.godot` in the editor, select `showcase/replay.tscn` and press **F6** to run that scene. The default project scene is the separate live receiver.

The fox walks away across a simulated desk and starts to return. Press **T** to compare the dot at its estimated foot position with the simulator's ring. Pause and press **M** to compare three ways of positioning the same fox on the same frame. The number in the upper right is the distance between the estimate and the simulator label, in original 640 × 360 pixels.

| Key | Action |
| --- | --- |
| Space | Pause or play |
| Left / Right | Step one image and pause |
| M | Cycle smooth multi-point correction (D), hard switching (W) and adjacent-frame tracking (A) |
| T | Show or hide the targets |
| R | Restart playback |
| Esc | Exit |

## What is replayed

`desk.zip` contains 180 synthetic JPEGs and a matching `poses.json` from 007-N, simulation clip 4, route r8. The loop covers the first 12 seconds at 15 samples per second. It ends before the return finishes. It includes all source samples, regardless of which frames the original display acknowledged.

The original [Godot fox](../scripts/pet.gd) animates at runtime. Only the position changes between trackers. All three use the recorded D heading, scale, speed and behavior. Stepping selects a recorded position and image while the animation clock is paused. The RGB compression is for playback only. The tracker originally saw the uncompressed images.

This example performs no model inference, opens no camera and needs no network, Python environment or checkpoints. This one excerpt does not measure performance across the test set.

## Rebuild and check

`pack_replay.py` documents the conversion. Rebuilding requires the original, separate 007-N session and 007-M6 simulation archives, NumPy and OpenCV. With those files available, run `python godot/showcase/pack_replay.py /path/to/familiar-research`. The exporter checks all simulator targets and D positions against the route archives before packaging.

A headless playback check passes through one loop and starts the next. Tested with Godot 4.7.2 on Windows.

```sh
godot --headless --path godot --fixed-fps 15 --quit-after 190 res://showcase/replay.tscn
```
