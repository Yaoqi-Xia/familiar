# Check the measurements

Run `python evidence/verify.py` from the repository root with Python 3.9+.
The script uses the standard library and reads files next to itself. It checks
the arithmetic and denominators of selected results from December 28–29, 2026.
The extracts contain numeric measurements and scenario labels. Replaying the
original models requires additional assets.

## Simulated desk

Both tables use 640 × 360 tracker coordinates at 15 Hz. Each row is one
post-placement step, including frames with poor tracking. Errors are Euclidean
distances, rounded to millipixels (`mpx`, 1/1000 pixel) for export. The means
weight each step equally. The export preserved every 20 px threshold decision.

* [H](h.csv) pairs 256 held-out clips from `data_h/test` with the primary
  seed's predictions in `memory_20261228/pred/test`. G3 tracks the original
  anchor. H2 combines a local planar chart and explicit motion. H3 adds
  recurrent correction and memory. The H3 versus G3 comparison changes several
  components. The H3 versus H2 paired interval includes zero. The outside flag
  refers to the original anchor. The moving target stays in frame.
* [M6](m6.csv) covers all 33 archived `smooth_m6/pred/long` clips with the
  origin continuously in frame. W switches directly between estimates. D
  retains a confirmed correction and limits each adjustment. Position error
  measures the residual between predicted and true contact. Step error measures
  the norm of the change in that residual, including the transition from the
  initial click. A jump requires step error strictly above 20 px. Other routes
  still showed jumps.

## Camera and Godot

[N](n.csv) contains frame numbers and relative microseconds from two operator-
started route checks. [Session metadata](sessions.json) identifies the runs.
The frame logs include the preview before each 60 s route. FPS divides the
number of frame intervals by their elapsed time. P95 uses linear interpolation
over the times from camera read completion to receipt of Godot's submission
acknowledgement. Exposure, driver buffering and display scanout are excluded.
Mismatch counts and route durations come from the session summaries. Neither
route has independent ground truth for physical movement. The six manual
errors come from a separate viewpoint trial on one desk.

## Action prediction

* The Q seed summaries use `world_q/summary.json`. First obstacle recall
  counts detections among 546 first encounters per seed. Counts were recovered
  from the recorded recall fractions and that denominator. Four-step error
  measures endpoint displacement in body lengths (L). C predicts local
  features, while E omits the feature objective and feedback. Both models use
  the same two training seeds. Shifting the requested action tests whether
  the feature prediction responds to commands.
* [Q routes](q_routes.csv) retains binary outcomes from
  `world_q/routes/episodes` for the primary seed. A safe arrival reaches
  the goal without collision or edge breach. The denominator excludes 32
  deliberately unreachable edge goals. The optional guard uses MoGe estimates.
* [Q updates](q_updates.csv) lists only fresh predictions from the final
  placement in the camera trial. Timestamps and frame indices are relative to
  that placement. Prediction rate uses the interval from the first to last
  fresh prediction. Camera rate uses the entire recorded placement. The live
  model displayed scores and had no control over the character.
