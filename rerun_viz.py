"""
This file includes helper code for drawing racing gates and a simple drone body model.
Only the gate drawing portion of `visualize_state_action_sequence` is implemented.

Complete the remaining TODOs to visualize:
- the drone trajectory
- the drone pose over time (position + orientation)
- action and kinematic time-series plots

Expected input:
  sequence: list of (x, u) pairs
    x: shape (21,) float32
    u: shape (4,)  float32

State layout (x):
  [x, y, z,                                                 Position (m)
   vx, vy, vz,                                              Velocity (m/s)
   ax, ay, az,                                              Acceleration (m/s^2)
   qw, qx, qy, qz,                                          Quaternion orientation
   wx, wy, wz,                                              Angular velocity (rad/s)
   u_roll_prev, u_pitch_prev, u_yaw_prev, u_thrust_prev,    Previous action
   battery_V]                                               Battery voltage (V)

Action layout (u):
  [u_roll, u_pitch, u_yaw, u_thrust]  all in [-1, 1]

Gate input:
  gates: np.ndarray, shape (N, >=8), each row:
    [gate_id, cx, cy, cz, qw, qx, qy, qz, ...]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rerun as rr


# Quaternion and rotation helpers (NumPy)
def _quat_rotate_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    Rotate vector v by unit quaternion q = [w, x, y, z].
    """
    q = np.asarray(q, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)

    w, x, y, z = q
    q_vec = np.array([x, y, z], dtype=np.float32)

    t = 2.0 * np.cross(q_vec, v)
    return v + w * t + np.cross(q_vec, t)


def _euler_to_rotmat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """
    Convert roll, pitch, yaw (rad) to a 3x3 rotation matrix.

    Convention: R = Rz(yaw) * Ry(pitch) * Rx(roll)
    (standard aerospace roll–pitch–yaw, body -> world).
    """
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)

    Rz = np.array(
        [
            [cy, -sy, 0.0],
            [sy, cy, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    Ry = np.array(
        [
            [cp, 0.0, sp],
            [0.0, 1.0, 0.0],
            [-sp, 0.0, cp],
        ],
        dtype=np.float32,
    )
    Rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, cr, -sr],
            [0.0, sr, cr],
        ],
        dtype=np.float32,
    )

    # body -> world
    return (Rz @ Ry @ Rx).astype(np.float32)


# Gate geometry helpers
def _make_gate_loops(
        center: np.ndarray,
        quat: np.ndarray,
        outer_size: float = 2.7,
        inner_size: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build outer and inner rectangular loops (in world frame) for a gate.

    - `center`: [3] gate center in world frame
    - `quat`:   [4] quaternion [w, x, y, z] for gate orientation
    - `outer_size`: outer square side (m)
    - `inner_size`: inner square opening side (m)
    """

    def square_points(size: float) -> np.ndarray:
        h = size * 0.5
        # In gate-local frame: plane at x=0, spanning y/z.
        return np.array(
            [
                [0.0, -h, -h],
                [0.0, h, -h],
                [0.0, h, h],
                [0.0, -h, h],
            ],
            dtype=np.float32,
        )

    outer_local = square_points(outer_size)
    inner_local = square_points(inner_size)

    def to_world(pts_local: np.ndarray) -> np.ndarray:
        return np.stack([_quat_rotate_np(quat, p) + center for p in pts_local], axis=0)

    outer_world = to_world(outer_local)
    inner_world = to_world(inner_local)

    # Close the loops by repeating the first point at the end
    outer_loop = np.concatenate([outer_world, outer_world[:1]], axis=0)
    inner_loop = np.concatenate([inner_world, inner_world[:1]], axis=0)

    return outer_loop, inner_loop


# Drone body model (in body frame)
_FRONT_SPAN = 0.18  # front motors Y distance (m)
_BACK_SPAN = 0.28  # rear motors Y distance (m)
_FB_DIST = 0.30  # distance between front/back motor lines (m)

_front_x = +_FB_DIST / 2.0
_back_x = -_FB_DIST / 2.0
_front_y_off = _FRONT_SPAN / 2.0
_back_y_off = _BACK_SPAN / 2.0

# Indexing: 0=front_left, 1=front_right, 2=back_left, 3=back_right
_DRONE_MOTORS_BODY = np.array(
    [
        [_front_x, +_front_y_off, 0.0],  # front-left
        [_front_x, -_front_y_off, 0.0],  # front-right
        [_back_x, +_back_y_off, 0.0],  # rear-left
        [_back_x, -_back_y_off, 0.0],  # rear-right
    ],
    dtype=np.float32,
)


def _drone_body_points_world(
        pos_world: np.ndarray,
        euler_rad: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """
    Given drone position [3] in world and Euler angles [roll, pitch, yaw] (rad),
    return:

      - motors_world: (4, 3) motor positions in world frame
      - arms: list of 2x3 arrays for X-shaped arms (two line segments)
      - cam_dir_world: (3,) camera direction in world frame
    """
    roll, pitch, yaw = float(euler_rad[0]), float(euler_rad[1]), float(euler_rad[2])
    R = _euler_to_rotmat(roll, pitch, yaw)  # body -> world

    motors_world = (R @ _DRONE_MOTORS_BODY.T).T + pos_world[None, :]

    # Arms as X:
    arm1 = np.stack([motors_world[0], motors_world[3]], axis=0)
    arm2 = np.stack([motors_world[1], motors_world[2]], axis=0)

    # Camera direction in body frame: forward + pitched up 40°
    cam_pitch_rad = np.deg2rad(40.0)
    cam_dir_body = np.array(
        [np.cos(cam_pitch_rad), 0.0, np.sin(cam_pitch_rad)],
        dtype=np.float32,
    )
    cam_dir_world = (R @ cam_dir_body).astype(np.float32)

    return (
        motors_world.astype(np.float32),
        [arm1.astype(np.float32), arm2.astype(np.float32)],
        cam_dir_world,
    )


# quaternion -> Euler conversion
def quat_to_euler_rpy(q: np.ndarray) -> np.ndarray:
    """
    Convert quaternion [w, x, y, z] to roll/pitch/yaw (rad).

    Convention: R = Rz(yaw) * Ry(pitch) * Rx(roll)  (body -> world)
    """
    q = np.asarray(q, dtype=np.float32).reshape(4, )
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])

    # Normalize
    n = np.sqrt(w * w + x * x + y * y + z * z)
    if n > 0.0:
        w, x, y, z = w / n, x / n, y / n, z / n

    # roll (x-axis rotation)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    # pitch (y-axis rotation)
    sinp = 2.0 * (w * y - z * x)
    sinp = np.clip(sinp, -1.0, 1.0)  # avoid NaNs
    pitch = np.arcsin(sinp)

    # yaw (z-axis rotation)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)

    return np.array([roll, pitch, yaw], dtype=np.float32)


# Small scalar logging helper
def _log_scalar(path: str, value: float) -> None:
    """Compat shim: log a single scalar using rr.Scalars."""
    rr.log(path, rr.Scalars(np.array([value], dtype=np.float32)))


# NOTE: thats the main function
# Simulator timestep (100 Hz)
SIM_DT = 0.01

# Motor colors: front motors highlighted in orange-red, rear motors in cyan-blue
_MOTOR_COLORS = np.array(
    [
        [255, 90, 40],   # front-left
        [255, 90, 40],   # front-right
        [40, 170, 255],  # rear-left
        [40, 170, 255],  # rear-right
    ],
    dtype=np.uint8,
)
_CAMERA_RAY_LENGTH = 0.6


# Visualization function
def visualize_state_action_sequence(
        sequence: list[tuple[np.ndarray, np.ndarray]],
        gates: np.ndarray,
        recording_path: str = "rollout.rrd",
        app_id: str = "flytrack_viz",
) -> None:
    """
    Visualize a rollout using Rerun and write it to `recording_path`.

    Args:
      sequence: list of (x, u) pairs where
        x: (21,) state
        u: (4,) action
      gates: array of gates, shape (N, >=8) with rows
        [gate_id, cx, cy, cz, qw, qx, qy, qz, ...]
      recording_path: output .rrd file
      app_id: rerun application id
    """
    if len(sequence) == 0:
        raise ValueError("Empty sequence")

    rr.init(app_id, spawn=False)
    rr.save(recording_path)

    # Static scene: world frame (+x forward, +y left, +z up) + gates
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    gates = np.asarray(gates, dtype=np.float32)
    if gates.ndim != 2 or gates.shape[1] < 8:
        raise ValueError("gates must have shape (N, >=8): [id, cx, cy, cz, qw, qx, qy, qz, ...]")

    gate_centers = gates[:, 1:4].astype(np.float32)
    gate_quats = gates[:, 4:8].astype(np.float32)
    gate_labels = [f"Gate {int(row[0])}" for row in gates]

    rr.log(
        "world/gates/centers",
        rr.Points3D(gate_centers, labels=gate_labels, radii=0.12),
        static=True,
    )

    outer_size = 2.7
    inner_size = 1.5
    for row, center, quat in zip(gates, gate_centers, gate_quats):
        gate_id = int(row[0])
        outer_loop, inner_loop = _make_gate_loops(center, quat, outer_size, inner_size)
        rr.log(
            f"world/gates/gate_{gate_id}/frame",
            rr.LineStrips3D([outer_loop, inner_loop]),
            static=True,
        )

    # Normalize sequence items once and log full 3D trajectory polyline
    parsed_sequence: list[tuple[np.ndarray, np.ndarray]] = []
    for t, (x, u) in enumerate(sequence):
        x_arr = np.asarray(x, dtype=np.float32).reshape(-1)
        u_arr = np.asarray(u, dtype=np.float32).reshape(-1)
        if x_arr.shape != (21,):
            raise ValueError(f"Step {t}: expected state x of shape (21,), got {x_arr.shape}")
        if u_arr.shape != (4,):
            raise ValueError(f"Step {t}: expected action u of shape (4,), got {u_arr.shape}")
        parsed_sequence.append((x_arr, u_arr))

    positions = np.stack([x[0:3] for x, _ in parsed_sequence], axis=0).astype(np.float32)
    rr.log("world/trajectory", rr.LineStrips3D([positions]), static=True)

    # Per-step dynamic logging: drone body pose + kinematic/action time series
    for t, (x, u) in enumerate(parsed_sequence):
        rr.set_time("step", sequence=t)
        rr.set_time("sim_time", duration=t * SIM_DT)

        pos = x[0:3]
        vel = x[3:6]
        quat = x[9:13]  # [qw, qx, qy, qz], body -> world
        body_rates = x[13:16]  # [wx, wy, wz] rad/s
        battery_v = float(x[20])

        euler = quat_to_euler_rpy(quat)
        motors_world, arms, cam_dir_world = _drone_body_points_world(pos, euler)

        rr.log(
            "world/drone/motors",
            rr.Points3D(motors_world, colors=_MOTOR_COLORS, radii=0.045),
        )
        rr.log(
            "world/drone/arms",
            rr.LineStrips3D(arms, radii=0.015),
        )
        rr.log(
            "world/drone/camera_ray",
            rr.Arrows3D(
                origins=pos[None, :],
                vectors=(cam_dir_world * _CAMERA_RAY_LENGTH)[None, :],
                colors=np.array([[255, 220, 0]], dtype=np.uint8),
                radii=0.015,
            ),
        )

        # Time-series scalars
        speed = float(np.linalg.norm(vel))
        angular_speed = float(np.linalg.norm(body_rates))
        _log_scalar("metrics/speed", speed)
        _log_scalar("metrics/angular_speed", angular_speed)
        _log_scalar("metrics/altitude", float(pos[2]))
        _log_scalar("metrics/battery_v", battery_v)

        _log_scalar("actions/roll", float(u[0]))
        _log_scalar("actions/pitch", float(u[1]))
        _log_scalar("actions/yaw", float(u[2]))
        _log_scalar("actions/thrust", float(u[3]))


# Default track gates: [id, x, y, z, qw, qx, qy, qz]
DEFAULT_GATES = np.array(
    [
        [0, 12.500000, 2.000000, 1.350000, -0.707107, 0.000000, 0.000000, 0.707107],
        [1, 6.500000, 6.000000, 1.350000, -0.382684, 0.000000, 0.000000, 0.923879],
        [2, 5.500000, 14.000000, 1.350000, -0.258819, 0.000000, 0.000000, 0.965926],
        [3, 2.500000, 24.000000, 1.350000, 0.000000, 0.000000, 0.000000, 1.000000],
        [4, 7.500000, 30.000000, 1.350000, -0.642788, 0.000000, 0.000000, 0.766044],
        [8, 18.500000, 22.000000, 1.350000, -0.087155, 0.000000, 0.000000, 0.996195],
        [9, 20.500000, 14.000000, 1.350000, 0.087155, 0.000000, 0.000000, 0.996195],
        [10, 18.500000, 6.000000, 1.350000, 0.382684, 0.000000, 0.000000, 0.923879],
    ],
    dtype=np.float32,
)


# Maximum acro angular rates (deg/s) for reconstructing omega from compact 22-col rollouts
_MAX_ACRO_RATES_DEG = np.array([618.0, 618.0, 120.0], dtype=np.float32)


def _load_rollout(path: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    data = np.load(path, allow_pickle=True)
    if data.ndim == 0 and isinstance(data.item(), dict):
        d = data.item()
        if "sequence" in d:
            data = d["sequence"]
        elif "states" in d and "actions" in d:
            return [
                (np.asarray(x, dtype=np.float32), np.asarray(u, dtype=np.float32))
                for x, u in zip(d["states"], d["actions"])
            ]
    if isinstance(data, np.ndarray) and data.ndim == 2:
        if data.shape[1] == 25:
            return [
                (np.asarray(row[:21], dtype=np.float32), np.asarray(row[21:25], dtype=np.float32))
                for row in data
            ]
        if data.shape[1] == 22:
            # Compact format (as in Moodle's example_rollout.npy):
            # [pos(3), vel(3), acc(3), quat(4), u_prev(4), battery_V(1), u(4)]
            max_rates_rad = np.deg2rad(_MAX_ACRO_RATES_DEG).astype(np.float32)
            seq: list[tuple[np.ndarray, np.ndarray]] = []
            for row in np.asarray(data, dtype=np.float32):
                x = np.empty(21, dtype=np.float32)
                x[0:13] = row[0:13]
                x[13:16] = row[13:16] * max_rates_rad
                x[16:20] = row[13:17]
                x[20] = row[17]
                u = row[18:22].copy()
                seq.append((x, u))
            return seq
    return [
        (np.asarray(x, dtype=np.float32), np.asarray(u, dtype=np.float32))
        for x, u in data
    ]


def _make_dummy_rollout(num_steps: int = 100) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate a smooth synthetic rollout from the start pad toward Gate 0 for quick testing."""
    seq: list[tuple[np.ndarray, np.ndarray]] = []
    start = np.array([18.6, 2.0, 0.2], dtype=np.float32)
    target = np.array([11.5, 2.0, 1.35], dtype=np.float32)
    for t in range(num_steps):
        s = t / max(num_steps - 1, 1)
        pos = start + s * (target - start)
        pos[1] += 0.4 * np.sin(2.0 * np.pi * s)
        pos[2] += 0.2 * np.sin(np.pi * s)

        vel = (target - start) / (num_steps * SIM_DT)
        vel[1] += 0.4 * (2.0 * np.pi / (num_steps * SIM_DT)) * np.cos(2.0 * np.pi * s)

        # Facing -x (yaw = pi) with gentle pitch/roll modulation
        yaw = np.pi + 0.15 * np.cos(2.0 * np.pi * s)
        cy, sy = np.cos(0.5 * yaw), np.sin(0.5 * yaw)
        q = np.array([cy, 0.0, 0.0, sy], dtype=np.float32)

        omega = np.array(
            [0.3 * np.sin(2.0 * np.pi * s), 0.2 * np.cos(2.0 * np.pi * s), -0.3 * np.sin(2.0 * np.pi * s)],
            dtype=np.float32,
        )
        u = np.array(
            [
                0.15 * np.sin(2.0 * np.pi * s),
                0.2 * np.cos(2.0 * np.pi * s),
                -0.1 * np.sin(2.0 * np.pi * s),
                0.25 + 0.1 * np.sin(np.pi * s),
            ],
            dtype=np.float32,
        )

        x = np.zeros(21, dtype=np.float32)
        x[0:3] = pos
        x[3:6] = vel
        x[9:13] = q
        x[13:16] = omega
        x[16:20] = u
        x[20] = 24.0 - (t * SIM_DT) / 60.0
        seq.append((x, u))
    return seq


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize a drone rollout with Rerun.")
    parser.add_argument(
        "--rollout",
        type=Path,
        default=None,
        help="Path to rollout .npy file (defaults to example_rollout.npy if present).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="rollout.rrd",
        help="Output .rrd recording path (default: rollout.rrd).",
    )
    args = parser.parse_args()

    default_rollout = Path("example_rollout.npy")
    if args.rollout is not None:
        if not args.rollout.exists():
            raise FileNotFoundError(f"Rollout file not found: {args.rollout}")
        sequence = _load_rollout(args.rollout)
        print(f"Loaded {len(sequence)} steps from {args.rollout}")
    elif default_rollout.exists():
        sequence = _load_rollout(default_rollout)
        print(f"Loaded {len(sequence)} steps from {default_rollout}")
    else:
        print(f"{default_rollout} not found; using a short dummy rollout for testing.")
        sequence = _make_dummy_rollout()

    visualize_state_action_sequence(sequence, DEFAULT_GATES, recording_path=args.out)
    print(f"Wrote {args.out}")
