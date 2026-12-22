"""Stock Asimov 1 velocity observation, in the order the actor was trained with.

Term order, widths and scales are the policy group in
``cyclotron.tasks.locomotion.velocity_env_cfg.ObservationsCfg``. Joint positions
are relative to the standing pose. Joint velocities use the trained scale of 0.1.
The command is body-frame ``(vx, vy, yaw rate)`` in m/s and rad/s, with scale 1.
``delayed_obs`` is evaluated at lag 0: the latest sample is inside the trained
lag range, and the real IMU delay is already in the measurement.
"""

from __future__ import annotations

import numpy as np

from .joints import POLICY_JOINTS

# Observation slots. These are not the action joint order.
SLOT_0_1 = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "waist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
)
SLOT_2_3 = (
    "left_hip_yaw_joint",
    "left_knee_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
)
SLOT_4_5 = (
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "right_wrist_yaw_joint",
    "left_wrist_yaw_joint",
)

JOINT_VEL_SCALE = 0.1
ANG_VEL_SCALE = 0.25

# (name, func, width, scale). Joint terms name their slot.
TERMS = (
    ("base_ang_vel", "delayed_obs", 3, ANG_VEL_SCALE),
    ("projected_gravity", "delayed_obs", 3, 1.0),
    ("command", "generated_commands", 3, 1.0),
    ("joint_pos_slot01", "joint_pos_rel", len(SLOT_0_1), 1.0),
    ("joint_pos_slot23", "joint_pos_rel", len(SLOT_2_3), 1.0),
    ("joint_pos_slot45", "joint_pos_rel", len(SLOT_4_5), 1.0),
    ("joint_vel_slot01", "joint_vel_rel", len(SLOT_0_1), JOINT_VEL_SCALE),
    ("joint_vel_slot23", "joint_vel_rel", len(SLOT_2_3), JOINT_VEL_SCALE),
    ("joint_vel_slot45", "joint_vel_rel", len(SLOT_4_5), JOINT_VEL_SCALE),
    ("actions", "last_action", len(POLICY_JOINTS), 1.0),
)

TERM_NAMES = tuple(name for name, _, _, _ in TERMS)
OBS_DIM = sum(width for _, _, width, _ in TERMS)
ACTION_DIM = len(POLICY_JOINTS)

_SLOTS = {
    "joint_pos_slot01": SLOT_0_1,
    "joint_pos_slot23": SLOT_2_3,
    "joint_pos_slot45": SLOT_4_5,
    "joint_vel_slot01": SLOT_0_1,
    "joint_vel_slot23": SLOT_2_3,
    "joint_vel_slot45": SLOT_4_5,
}


def _vector(name: str, value, size: int) -> np.ndarray:
    if value is None:
        raise ValueError(f"{name} is missing")
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be {size} finite floats")
    return array


def _slot(name: str, values: np.ndarray) -> np.ndarray:
    index = [POLICY_JOINTS.index(joint) for joint in _SLOTS[name]]
    return values[index]


def observation(
    policy_pos, policy_vel, projected_gravity, base_ang_vel_b, command, last_action, default_pose
) -> np.ndarray:
    """One actor input, float32, length ``OBS_DIM``.

    ``policy_pos`` and ``policy_vel`` are URDF joint order, ankles as pitch and roll.
    Positions are relative to ``default_pose``, the standing pose the action offset
    uses. ``command`` is ``(vx, vy, yaw rate)``. ``last_action`` is the previous raw
    network output, zeros until the first evaluation.
    """
    position = _vector("joint position", policy_pos, ACTION_DIM)
    velocity = _vector("joint velocity", policy_vel, ACTION_DIM)
    gravity = _vector("projected gravity", projected_gravity, 3)
    angular = _vector("base angular velocity", base_ang_vel_b, 3)
    twist = _vector("command", command, 3)
    previous = _vector("last action", last_action, ACTION_DIM)
    default = _vector("default pose", default_pose, ACTION_DIM)
    relative = position - default
    parts = {
        "base_ang_vel": angular * ANG_VEL_SCALE,
        "projected_gravity": gravity,
        "command": twist,
        "actions": previous,
    }
    for name in _SLOTS:
        source = relative if name.startswith("joint_pos") else velocity
        scale = 1.0 if name.startswith("joint_pos") else JOINT_VEL_SCALE
        parts[name] = _slot(name, source) * scale
    return np.concatenate([parts[name] for name, _, _, _ in TERMS]).astype(np.float32)
