# Report

## Task 1

## Task 2

### Implementation
The rollout visualizer is implemented in `rerun_viz.py` via `visualize_state_action_sequence(sequence, gates, recording_path="rollout.rrd", app_id="flytrack_viz")`, which logs static track geometry, dynamic 3D drone poses, and synchronized scalar time series into a `.rrd` recording for inspection in the Rerun viewer (`https://rerun.io/viewer`).

- **Coordinate & orientation conventions**: The world frame is configured as right-handed with `+z` up (`rr.ViewCoordinates.RIGHT_HAND_Z_UP`: `+x` forward, `+y` left, `+z` up). Drone and gate orientations use scalar-first unit quaternions `(qw, qx, qy, qz)` mapping body to world frame; drone quaternions (`x[9:13]`) are converted to roll-pitch-yaw Euler angles with `quat_to_euler_rpy` before transforming the body model into world coordinates via `_drone_body_points_world`.
- **Static scene (`static=True`)**: Logged once so it persists across all timesteps:
  - World coordinate convention (`world`),
  - Labeled gate centers (`world/gates/centers`) and outer/inner rectangular gate frames (`2.7 m` / `1.5 m`) built with `_make_gate_loops` (`world/gates/gate_<id>/frame`),
  - Full 3D flight trajectory polyline extracted from `x[0:3]` (`world/trajectory` via `rr.LineStrips3D`).
- **Dynamic per-step logging**: For each step `t`, both a discrete sequence timeline (`rr.set_time("step", sequence=t)`) and a physical timeline (`rr.set_time("sim_time", duration=t * 0.01)` at 100 Hz) are set so 3D playback stays synchronized with scalar plots:
  - **Drone body**: Four motor positions (`world/drone/motors`, color-coded orange-red for front and cyan-blue for rear motors so heading is immediately visible), X-shaped arms (`world/drone/arms`), and the 40° upward-pitched forward camera ray (`world/drone/camera_ray` via `rr.Arrows3D`).
  - **Time-series scalars**: Linear speed `||v||_2` (`metrics/speed`), angular speed `||omega||_2` (`metrics/angular_speed`), altitude `z` (`metrics/altitude`), battery voltage (`metrics/battery_v`), and all four normalized action components (`actions/roll`, `actions/pitch`, `actions/yaw`, `actions/thrust`).

### Usage & Debugging Workflow
`rerun_viz.py` provides a `__main__` CLI (also exposed as `nix run .#task2`) that loads `example_rollout.npy` when present (or a synthetic fallback rollout for quick pipeline verification) and writes `rollout.rrd`. During `nix build .#submission`, `rollout.rrd` is generated reproducibly and packaged into the submission zip.

Opening `rollout.rrd` in Rerun lets us verify coordinate/quaternion sign conventions visually (confirming front motors and the camera ray align with flight direction), inspect gate alignment and clearances in 3D, and correlate trajectory anomalies (e.g., oscillations, command saturation, or gate misses) directly against the synchronized action and speed plots.

## Task 3

### Task 3.1 Implementation of `DroneRaceEnv`

Implemented reset:
First we split the keys to have one for randimized position and one for randomized yaw angle. After that applying the randomization to the starting position `START_POS` and calculating yaw by using the starting position and the position of the first gate `ENVIRONMENT[0]`.
Also applying randomization of 0.2 therefore approximately 11 degrees to the orientation. Next calculation the quaterinons with `yaw_to_quat`. After that filling in the calculated `x0` together with 0 for `gate_index`and `step_count`into a new `EnvState`. Using `_obs_from_state`to calculate the new observation from the `EnvState`.

#### OPTIONAL TODOs: 
 - do not always start at gate 0 but slightly after a random gate (strongly recommended)
 - sample domain randomization parameters and store them in EnvState 

### Task 3.2 Train a PPO agent using `purejaxrl`

### Task 3.3 Experiment tracking with `mlflow`
