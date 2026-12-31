# Experiment 007 — Spatial memory

[007-Q first-person RGB and geometry](007-Q.md) predicts foot and forward features under candidate commands. The new target improved action sensitivity, but the predicted motion and closed-loop navigation missed the gates. Metrics (local archive) · [Fixed obstacle examples](../../docs/media/routes.png) · [Real desk trace](../../docs/media/cup-scores.png).

[007-P action-conditioned prediction](007-P.md) compares body-aligned and desk-aligned views, independent yaw, memory and prediction objectives. View the paired metrics (local archive) or see the closed-loop trajectories (local archive). The primary view B improves conditional prediction. Autonomous obstacle avoidance remains open.

[007-O6 perspective rendering](007-O6.md) places a fixed-size fox in front of a moving Godot camera. Compare the [synthetic pass](../../run_007_demo_o6.cmd) and [operator-started camera check](../../run_007_check_o6.cmd). Median foot-relative reference point error fell from 6.35 to 0.88 px on eight simulated camera passes. Read the paired scores (local archive).

[007-O local support and walkability](007-O.md) evaluates the [live geometry prototype](../../run_007_live_o.cmd), its [guided test](../../run_007_check_o.cmd), [offline demo](../../run_007_demo_o.cmd) and four simulation controls (local archive). Plane registration stayed independent. Collision risk fell on the 256 simulated scenes, while incomplete coverage, missed detours and edge errors prevented acceptance.

[007-N live camera and Godot](007-N.md) connects frozen M6-D to a user-selected origin and a scripted 3D pet. [Start the live window](../../run_007_live_n.cmd), [check both radii](../../run_007_check_n.cmd) or [use simulated RGB](../../run_007_demo_n.cmd). Both operator-started runs reached 6 and 8 L in logical coordinates. The separate viewpoint-change trial missed the stationary target at 10.14 px. Review manual checks (local archive) or [see the synthetic preview](../../docs/media/desk.png).

[007-M6 stable multi-point correction](007-M6.md) evaluates the original 103 jumps, paired long routes through 8 L and unrestricted travel, and six new cameras. Watch the comparison (local archive), [compare both evaluations](../../docs/media/stability.png) or inspect the jump audit (local archive).

[007-M5 in-frame localization](007-M5.md) compares M0 with per-frame projection, fusion, fixed single and multi-point references, and simulator-only controls. Watch the comparison (local archive), read the chart (local archive) or inspect the diagnostics (local archive).

[007-M compact localization and E3 matching](007-M.md) removes the recurrent agent from contact estimation, evaluates first-view and recent reference patches, and isolates template placement with a simulator control. Watch the replay (local archive), see the chart (local archive) or check the thresholds (local archive).

[007-L perspective in body lengths](007-L.md) compares five first-view projections using frozen H3. Watch the replay (local archive), view the scores (local archive) or inspect the independent controls (local archive).

[007-K clean RGB and desk projection](007-K.md) tests the two existing H3 heads, multi-point supervision and [stationary re-registration](007-K3.md). The reference remains H3. [Replay validation scenes](../../run_007_projection_k.cmd), review the results (local archive) or watch the four-way comparison (local archive).

[007-J composite RGB](007-J.md) compares clean fine-tuning, fixed and perspective discs and a separate 192-dimensional body read. [Run the viewer](../../run_007_composite_j.cmd), see the three views (local archive) or compare the locked models (local archive).

[007-I frozen scale diagnostics](007-I.md) isolate the initial scale and perspective errors and evaluate body-relative commands on independent virtual targets. Review the chart (local archive) or play the comparison (local archive).

[007-H agent and environment memory](007-H.md) compares a moving visible pet against fixed-reference, local tracking and recurrent controls as its original desk contact disappears. [Open the interactive viewer](../../run_007_memory_h.cmd).

[007-G joint camera and body motion](007-G.md) tests one moving RGB camera, a moving logical body and a five-point visual control. [Try the interactive viewer](../../run_007_joint.cmd) or compare the predictions (local archive).

[007-F5 anchor diagnostics](007-F5.md) tests the frozen models for spawn location, anchor distance, path length, reset policy and local projection with multiple reference points.

[007-F moving logical body](007-F.md) compares a fixed click, explicit command integration, recurrent Agent memory, numeric body feedback and an internal marker. The camera stays still while the pet moves. [Try the WASD viewer](../../run_007_body.cmd).

[007-E visible anchoring](007-E.md) compares frozen C with the 004 control, a template matcher and two local refiners at native resolution.

[007-C2 training comparisons](007-C2.md) cover the follow-up experiments on sample order, training duration and scene diversity.

[007-D memory ablation](007-D.md) measures the effect of carrying the Agent Token and eight memory slots across video frames.

Can a monocular tracker keep a virtual pet at a fixed desk location when the viewer moves? **007-A** checks synthetic RGB and labels. **007-B** fits eight clips. [**007-C**](#007-c-procedure) trains from scratch on a larger simulation and tests other scenes. Four independent clicks per video probe different locations. The experiment leaves real-camera transfer, the contribution of memory, predictive learning, control and Godot animation for later stages.

## Reproduce

### 007-J training storage after 2026-12-29

The [007-J](007-J.md) fine-tuning runs regenerated H training images under `composite_j/data`. The second cleanup (local archive) removed those 1,088 training archives and the 7,488 derived NumPy feature files for A, B, C, A0, B0 and C0 across train, trainlong, pilot and val. It retained the 128 fresh evaluation clips, source pilot and validation data, all weights, original recovery archives, scores and demonstrations. The current 007-O6 viewer requires none of the removed files.

For historical J tests, use the original CUDA environment from `experiments/007_spatial_memory`. Run `python -B -s cache_j.py --splits pilot --arms C` for the C0 pilot fixture or `python -B -s cache_j.py --splits pilot val` for all pilot and validation features. These smaller checks can use the retained inputs directly.

Only a full J training reproduction needs the large files below. Generate the inputs before starting the cache builder, which waits for each file. The original H label archives and checksums in `storage_20261228` are required. Full regeneration consumes about 102 GiB.

```powershell
python -B -s prepare_j.py generate --splits train trainlong
python -B -s prepare_j.py verify --splits train trainlong
python -B -s cache_j.py
```

### Training storage after 2026-12-28

Existing viewers, weights, pilot data, validation and evaluation sets, prediction files and reports were retained. The cleanup manifest (local archive) identifies 3,629 removed simulation archives and one 6.55 GB grayscale training array. The storage folder (local archive) contains five ZIP files with the original relative paths and byte-checked NPZ members excluding `rgb.npy` and `small.npy`. Keep these separate from the raw datasets. Partial NPZ files can prevent a generator from filling in missing frames.

| Source | Removed | Kept for checks |
| --- | ---: | --- |
| C train | 509 | Clips 0, 63 and 127 |
| C2 train | 1,522 | The 14 clips in `test_scene_c2.CHECKS` |
| E cache | 1 | All except `refine_20261227/cache/train.npy`. The original manifest describes the historical build. |
| F train | 0 | All 2,048 clips. Scoring checks seed separation and the archive test checks every sample. |
| G train | 510 | Groups 0 and 321 |
| H train and trainlong | 1,088 | All derived features, tracks and plane labels |

To rebuild missing images for a future run, use only the relevant commands below from the repository root. The C and C2 generators reuse existing evaluation scenes. Full training-archive tests require their respective original splits. The C2 common-training comparison also loads all of C train. To rebuild E crops, restore C and C2 first and choose a fresh output folder. These commands perform generation or frozen feature preparation only. Rendering can differ across hardware or library versions.

```powershell
$py = 'python'
$d = 'experiments/007_spatial_memory'
$r = 'runs/007_spatial_memory'
& $py -B -s "$d/scene.py" --full "$r/data_c"
& $py -B -s "$d/scene_c2.py" --output "$r/data_c2"
& $py -B -s "$d/inputs_e.py" --out "$r/refine_rebuild"
& $py -B -s "$d/scene_g.py" --splits train
& $py -B -s "$d/scene_h.py" --splits train trainlong
```

### Running earlier stages

From the repository root in PowerShell, choose a stage explicitly.

```powershell
.\run_007_memory.cmd A --data runs/007_spatial_memory/new_pilot
.\run_007_memory.cmd review --data runs/007_spatial_memory/new_pilot
.\run_007_memory.cmd B --data runs/007_spatial_memory/new_pilot
```

For 007-C, generate the disjoint splits once and then start a fresh run. The commands below use the default `runs/007_spatial_memory/data_c` folder. Generation resumes at missing clips. Matching seed and motion fields alone cannot detect a changed renderer. Use a new `--data` folder for a revised simulation.

```powershell
.\run_007_memory.cmd C --generate
.\run_007_memory.cmd C
```

The default pilot folder is pilot_a (local archive). Stage A creates 20 clips and refuses to replace existing clips. The review command recomputes summary counts and preview files. B always uses clips 00 through 07. It creates a new timestamped run under `runs/007_spatial_memory`. Use `B --weights <path-to-tracker.pt>` to replay an existing checkpoint without training. No command opens a camera or downloads assets.

The launcher accepts `FAMILIAR_SIM_PYTHON`, then checks the local sim environment and then Python on PATH. The pilot used Python 3.12.15, MuJoCo 3.16.0, PyTorch 2.14.1+cu126, OpenCV 5.0.0, NumPy 2.5.4 and Pillow 13 on Windows 11 with an RTX 4060 Laptop GPU. All data and weights belong to Familiar. Rendering requires a working OpenGL context. Training uses CUDA. Set `FFMPEG_BINARY` to an FFmpeg executable with libx264 for MP4 export. The fallback format is animated WebP.

## 007-A procedure

[scene.py](scene.py) renders 20 deterministic scenes at 640 × 360 with 48 frames at 15 Hz per clip. Seeds 70000–70019 vary the wood texture, colors, object placements, camera intrinsics, light and motion. Independent random streams control scene construction, camera motion and anchor sampling. The camera translates, pitches, approaches, follows mixed motion, watches a moving cup, or turns away and returns. The four points sit on the desk plane. No marker geometry enters the RGB rendering.

Each NPZ stores raw RGB, pixel-center projections `xy`, visibility labels `vis` (0 visible, 1 occluded, 2 outside), and audit metadata including pose, focal length and ray depths. A ray at the continuous projected position decides visibility inside the image. A second check compares with the nearest rendered depth pixel. [test_scene.py](test_scene.py) also renders separate 10 mm radius spheres from archived poses and compares silhouette centroids against projected points, excluding centers less than 12 px from an edge.

## 007-A results on 2026-12-26

The 20-clip overview (local archive) shows representative frames. The annotated replay (local archive) covers clips 00–07. All overlays are diagnostic and added after capture.

| Check | Observed |
| --- | --- |
| 960 frames, 3,840 point labels | 3,710 visible, 54 occluded, 76 outside |
| Start and end of each clip | All four points visible |
| Depth-buffer disagreement at a 3 mm occlusion threshold | 0 of 3,764 in-frame points |
| Absolute ray vs pixel depth difference, median / p95 / max | 0.426 / 1.012 / 2.995 mm |
| Sphere centroid discrepancy, 395 checks, median / p95 / max | 0.082 / 0.168 / 0.205 px |

The scenes share a desk layout and four approximate anchor regions. The occluder is a sliding cup over one region. This pilot uses ideal camera intrinsics and procedural wood. It does not cover real hands, sensor artifacts, varied furniture, or physical calibration error.

## 007-B procedure

[run.py](run.py) resizes the image to 224 × 126, adds 49 rows of padding above and below, and maps clicks with the same pixel-center transform. Each sequence starts with four queries. Each query sees only its initial position, RGB and its own recurrent state. Reference features stay fixed within each sequence. All four queries share frame encoding.

[network.py](network.py) uses a four-layer convolutional stem, a 56 × 56 detail map and 196 visual tokens of width 192. Six ViT blocks encode each frame without mixing times. Two recurrent blocks update one Agent Token and eight memory tokens per query with cross-attention, self-attention and a learned gate. The rendering head produces a 56 × 56 heatmap, two offsets at each cell and three visibility logits. Inference selects a peak and averages predictions within its 3 × 3 neighborhood.

[objective.py](objective.py) uses Gaussian heatmap cross-entropy, local offset and expected-position Smooth L1 losses, and a 0.5-weighted visibility cross-entropy. Class weights use the square root of the visible-to-class count ratio, capped at eight. Only visible labels contribute to position losses. [fit.py](fit.py) uses AdamW with peak learning rate 0.0003, weight decay 0.05, 5% warmup, cosine decay and gradient norm clipping at 1. Each step accumulates four microbatches of two clips. Each microbatch normalizes its losses separately. Memory crosses the 16-frame gradient boundaries. CUDA graphs replay the same computation with fresh input buffers.

The frozen checkpoint is scored in FP32. [metrics.py](metrics.py) excludes each initial query and counts every truly visible point, even if hidden by the model. The targets are mean visible error below 2 px at 224 input scale, three-class accuracy above 98%, and distinct tracks. A collapse is a predicted separation at most 2 input pixels for two visible anchors separated by at least 10 input pixels. The confusion matrix uses ground truth rows and prediction columns.

## 007-B results on 2026-12-26

**Training-set fit passed.** The checkpoint (local archive) learned 32 anchor trajectories from eight fixed clips. This result establishes that the training pipeline can fit the examples. Transfer to new scenes and the contribution of memory remain untested.

The training log (local archive) records the BF16 forward pass before each optimizer update. Seed 7 initialized all 4,578,707 parameters from scratch. The run allowed 240 iterations. Candidate checkpoints minimized mean input-pixel error plus 40 times the misclassification fraction. An early stop required a best score, mean error below 1.45 px and accuracy above 99%. The run stopped on check 164 after 163 updates, taking 128.8 s including graph warmup. Peak allocated and reserved PyTorch memory were 2,977 and 3,370 MiB. These exclude the display driver and other processes.

Reproduce the streaming evaluation (local archive) by loading the frozen checkpoint. The command runs one frame per step and resets memory at the start of each video.

```powershell
.\run_007_memory.cmd B --weights runs/007_spatial_memory/20261226_121523_786282/tracker.pt
& 'python' -B -s -m unittest discover -s experiments/007_spatial_memory -v
```

| Measurement | Result |
| --- | --- |
| Visible points after initialization | 1,431 of 1,504 point-frames |
| Mean / median / p95 error at 224 input scale | 0.784 / 0.697 / 1.737 px |
| Mean / median / p95 error at 640 × 360 | 2.240 / 1.992 / 4.963 px |
| Largest visible error | 10.916 px, clip 03, frame 07, point D |
| Three-class accuracy | 1,490/1,504 (99.07%) |
| Another visible target closer than the assigned target | 0/1,431 |
| Collapsed pairs | 0/2,055 |

| Ground truth | Predicted visible | Predicted occluded | Predicted outside |
| --- | ---: | ---: | ---: |
| Visible | 1,417 | 9 | 5 |
| Occluded | 0 | 37 | 0 |
| Outside | 0 | 0 | 36 |

**Recovery lag.** All four returns missed their first visible frame. Returning from cup occlusion took 6 and 2 frames for point A in clips 04 and 06. Returning to view took 3 and 2 frames for points A and C in clip 05. In each case the first visible prediction was within 2 input pixels. These are 0.13–0.40 s of simulated video at 15 Hz. They exclude hardware latency. Two returns share one camera turn, and all cup occlusions concern the same approximate anchor region.

See the prediction replay (local archive) and diagnostic frames (local archive). A cyan ring marks truth and an amber cross marks predicted position. Visible targets show the predicted coordinate even if the classifier would hide the pet. The state columns identify those misses.

**Checks.** All 11 unit tests passed, including state carry across chunks, independent queries, masking hidden coordinates and gradient flow. Comparing the original full-clip pass against the frozen frame-by-frame replay gave identical class predictions and at most 0.024 px displacement between coordinates. Both MP4 files decoded through all 384 frames. The other 12 pilot clips served only for data checks. No real camera or formal training was used.

## 007-C procedure

[scene.py](scene.py) generates 640 independent MuJoCo scenes with 30,720 RGB frames at 640 × 360, 15 Hz. Each clip lasts 48 frames. Each of its four targets is a stationary point on the desk. Camera pose and depth serve as simulator labels or checks. The model sees the four initial clicks once, then RGB and recurrent state. It never sees a drawn target. Each new clip starts with fresh state.

| Split | Scene seeds | Clips | Use |
| --- | --- | ---: | --- |
| Training | 730000–730511 | 512 | Optimization only |
| Validation | 740000–740063 | 64 | Checkpoint selection |
| Test | 750000–750063 | 64 | Frozen streaming evaluation |

Desk textures, layout, colors, lighting, camera intrinsics, trajectory and query positions vary. Validation and test each contain 48 scenes from the training material families and 16 scenes with crosshatch surfaces. This last family is absent from training but participates in validation. The desk template, object types, camera paths and point sampling rules remain related across splits. Clips begin and end with all four points visible. The only visibility obstacle in the occlusion clips is a moving cup.

[formal.py](formal.py) uses the same 4,578,707-parameter architecture and losses as 007-B, initialized from seed 71 with no pretrained weights. The encoder, memory and rendering head learn together. Visibility class weights are fixed at 1, 6 and 6 in visible, occluded and outside order. [curriculum.py](curriculum.py) shuffles eligible clips and uses each once before repeating. Each epoch draws 512 clips. Flips and brightness gains apply consistently over time. Starting in epoch 7, a 30% chance of blending each image with its predecessor simulates motion blur.

| Epochs | Eligible clips | Motion | Recurrent gradient span |
| --- | ---: | --- | ---: |
| 1–3 | 128 | Slow lateral, pitch and approach | 16 |
| 4–6 | 256 | Faster and combined movement added | 16 |
| 7–9 | 461 | Includes cup occlusion and blur | 32 |
| 10–12 | 512 | Includes exits and returns | 32 |

[trainer_c.py](trainer_c.py) uses BF16 autocast and 768 AdamW updates. Each update averages four separately normalized microbatches of two clips. The learning rate rises to 0.0003 over 38 updates and decays to zero on a cosine schedule. Weight decay is 0.05 and the gradient norm limit is 1. State persists across gradient boundaries. Validation uses causal full clips in FP32. The earliest minimum of **mean 224-scale error + 40 × (1 − visibility accuracy)** determines the checkpoint. Selection is written to disk before the first test read. Test inference operates one frame at a time in FP32 on eight independent video streams.

### 007-C proposed acceptance checks

Exclude frame zero. Include every truly visible target when computing position error, even if predicted hidden. The 720p equivalents double distances measured at 640 × 360 assuming a proportional resize. The network input is a 224 × 126 area resize padded to 224 × 224. No 1280 × 720 frame was rendered or tested.

* Median error at most 3 px and p95 at most 5 px at the 720p equivalent scale.
* Display at least 95% of visible targets and classify at least 95% of all target states correctly. Count all displays of a fully occluded point as false overlays, with a target of zero.
* After a point returns, display that same point within 5 equivalent pixels in at most 0.5 s. At 15 Hz this allows delays of zero through seven frames. A new disappearance or the end of a clip closes the recovery window.
* Sustain at least 15 single-stream frames per second and keep training memory under 7 GB. Use PyTorch memory counters and measure [single-stream latency](benchmark_c.py) separately from batch test throughput.

For context, the static baseline repeats the first click forever. It uses no learned state or image updates. The comparison measures the practical gain over staying at the same screen pixel. It cannot isolate the contribution of the memory tokens.

### Verification and replay

All 20 tests passed on 2026-12-26. [test_scene_c.py](test_scene_c.py) independently reprojected 2,112 points from 11 training and validation clips. Maximum discrepancy was 0.000032 px. Of 2,073 in-frame rays, two disagreed with a 5 mm depth test at the nearest pixel on a cup edge or contact. Realigning the pixel center to the ray gave the correct object ID on both, with depth discrepancies of 0.442 mm or less. All 33 sampled RGB frames produced the archived input resize exactly.

The Intel OpenGL device reproduced the archived frames byte for byte. Importing PyTorch first switched OpenGL to the NVIDIA GPU on this laptop. In that case the average channel difference across the 33 frames was 0.99 on a 0–255 scale, with a worst frame mean of 1.51. The cross-device check tolerates a mean below 2 and fewer than 0.01% of channels differing by more than 16 per frame. The archived RGB and training inputs are unchanged.

The run below uses the same Python environment as 007-B, with Matplotlib 3.11.2 for plots and FFmpeg with libx264 for MP4 output. To rebuild the diagnostics from the frozen predictions or repeat the latency test, use the recorded data directory. To resume an interrupted training run, use `C --resume <run-folder>` before test predictions exist.

```powershell
$run = 'runs/007_spatial_memory/formal_20261226_123328_610495'
.\run_007_memory.cmd C --render $run
.\run_007_memory.cmd C --timing $run
```

## 007-C results on 2026-12-26

**The tracker improved over a stationary click but failed the spatial anchoring and visibility checks.** On 64 independent test scenes the mean error fell by 47.7% relative to holding the initial click. The gain was concentrated on familiar surface families. Every test point was classified as visible, even during occlusion and after leaving the image.

The run (local archive) completed all 12 epochs in 656.9 s through selection (local archive), including initialization of the training graphs, data loading, validation and checkpoint writes. The epoch 11 weights (local archive) at update 704 minimized the validation score at 8.390. History (local archive) and curves (local archive) show the full run. The validation prediction was always visible in all 12 epochs. The test split was first read after selection. The three data splits occupy 22.21 GiB.

### Position and transfer within simulation

Distances below use the original 640 × 360 image. The per-clip comparison counts scenes whose mean visible error was lower than the static baseline. Overall errors pool visible point-frames, excluding frame zero.

| Test group | Visible point-frames | Mean error | Static mean | p95 error | Scenes improved |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 11,634 | 21.67 px | 41.47 px | 62.65 px | 58/64 |
| Standard | 8,722 | 16.51 px | 42.77 px | 36.69 px | 48/48 |
| Crosshatch | 2,912 | 37.14 px | 37.59 px | 95.33 px | 10/16 |

The overall median was 10.18 px. At 224 input scale the mean, median and p95 were 7.59, 3.56 and 21.93 px. The three corresponding **scaled 720p equivalents** were 43.35, 20.35 and 125.31 px. Both proposed localization thresholds failed. Only 934/11,634 visible targets (8.03%) were displayed within 5 equivalent pixels, versus 4.57% for a fixed click. A different visible target was closer for 393/11,583 decisions with peers. Two of 17,036 well-separated visible pairs collapsed.

Crosshatch clips use different scene seeds and a slightly different mix of motion types. This comparison shows limited robustness in that group. It does not measure the causal effect of swapping only a texture. During camera exits and returns, mean error across visible points was 84.75 px. The other five motion groups ranged from 12.10 to 21.12 px.

### Visibility and recovery

Of 12,032 decisions, 11,634 were truly visible, 139 were occluded and 259 were outside. Every prediction was visible. Coverage was 100% and overall accuracy 96.69%. Both exceed the numeric targets but are exactly what an always-visible rule scores. Recall for occlusion and outside was zero. All ten cup clips contained false overlays. The half-second recovery test checks position and visibility together. A return can count as accurate even when the model never hid the point during the preceding gap.

| Return type | Events | Within 0.5 s | Later | Never accurate in the visible interval | Mean error on first frame back |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cup occlusion | 25 | 6 | 4 | 15 | 30.95 px |
| Out of view | 15 | 0 | 4 | 11 | 222.33 px |
| Combined | 40 | 6 | 8 | 26 | — |

### Runtime and artifacts

Peak PyTorch allocation and reservation were 2,872 and 4,262 MiB on the RTX 4060 Laptop GPU. Both meet the memory goal. The single-stream timing (local archive) measured 149.9 fps over 384 validation frames after 48 warmup frames. Median and p95 latency were 6.33 and 8.94 ms. Measurement starts with 640 × 360 RGB in RAM and ends with four decoded coordinates and classes on the CPU. Camera capture, storage, Godot, display and Jetson performance are outside this timing.

See the 25.6 s test replay (local archive), example frames (local archive), per-clip table (local archive), test metrics (local archive) and saved predictions (local archive). The replay decoded through all 384 frames. Cyan rings mark the simulator projection and amber crosses show the estimate. Each material group includes a near-median example, a worst case and two challenging returns. These are diagnostic selections. The scores cover all 64 clips. Recovery event indices are local to each reported subset. Add 48 for the crosshatch group or use the motion group's `clips` list to map back to file indices.

Only 1,252 of 98,304 training point-frames were occluded and 2,053 were outside. The curriculum introduced the last class with three epochs remaining. These are possible contributors to the visibility failure. This run did not isolate their effects. The experiment used one initialization, short clips and static targets. It provides no real-camera evidence, no memory ablation and no evidence about action learning or a replacement for SLAM.
