"""Asimov 1 joint order for the on-robot velocity runtime.

The policy acts in the URDF order cyclotron trains: 23 joints, ankles as pitch and
roll. The robot reports, and ``Robot.trajectory`` accepts, the 25-actuator firmware
order from menlo-sdk and the Asimov robot-control docs. In that reported frame the
ankle slots are motors A and B. The SDK turns those into the pitch and roll the
firmware reads on a trajectory. Neck yaw and neck pitch are not policy joints; a
caller holds them.
"""

from __future__ import annotations

# menlo.asimov.robots.ASIMOV_1_BIPED_JOINTS, which is RobotState.joint_pos order.
FIRMWARE_JOINTS = (
    "L_Hip_Pitch",
    "L_Hip_Roll",
    "L_Hip_Yaw",
    "L_Knee",
    "L_Ankle_A",
    "L_Ankle_B",
    "R_Hip_Pitch",
    "R_Hip_Roll",
    "R_Hip_Yaw",
    "R_Knee",
    "R_Ankle_A",
    "R_Ankle_B",
    "L_Shoulder_Pitch",
    "L_Shoulder_Roll",
    "L_Shoulder_Yaw",
    "L_Elbow",
    "L_Wrist_Yaw",
    "R_Shoulder_Pitch",
    "R_Shoulder_Roll",
    "R_Shoulder_Yaw",
    "R_Elbow",
    "R_Wrist_Yaw",
    "Waist_Yaw",
    "Neck_Yaw",
    "Neck_Pitch",
)

# cyclotron.assets.robots.asimov_1.ASIMOV_1_JOINT_NAMES. Kept here so this package
# does not import Isaac Lab. tests/test_robot_runtime.py checks the two lists match.
POLICY_JOINTS = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_yaw_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_yaw_joint",
)

# Firmware name for each policy joint that is one actuator. Ankles are a pair.
DIRECT_JOINTS = {
    "left_hip_pitch_joint": "L_Hip_Pitch",
    "left_hip_roll_joint": "L_Hip_Roll",
    "left_hip_yaw_joint": "L_Hip_Yaw",
    "left_knee_joint": "L_Knee",
    "right_hip_pitch_joint": "R_Hip_Pitch",
    "right_hip_roll_joint": "R_Hip_Roll",
    "right_hip_yaw_joint": "R_Hip_Yaw",
    "right_knee_joint": "R_Knee",
    "waist_yaw_joint": "Waist_Yaw",
    "left_shoulder_pitch_joint": "L_Shoulder_Pitch",
    "left_shoulder_roll_joint": "L_Shoulder_Roll",
    "left_shoulder_yaw_joint": "L_Shoulder_Yaw",
    "left_elbow_joint": "L_Elbow",
    "left_wrist_yaw_joint": "L_Wrist_Yaw",
    "right_shoulder_pitch_joint": "R_Shoulder_Pitch",
    "right_shoulder_roll_joint": "R_Shoulder_Roll",
    "right_shoulder_yaw_joint": "R_Shoulder_Yaw",
    "right_elbow_joint": "R_Elbow",
    "right_wrist_yaw_joint": "R_Wrist_Yaw",
}

# (pitch joint, roll joint, motor A, motor B), left then right.
ANKLE_PAIRS = (
    ("left_ankle_pitch_joint", "left_ankle_roll_joint", "L_Ankle_A", "L_Ankle_B"),
    ("right_ankle_pitch_joint", "right_ankle_roll_joint", "R_Ankle_A", "R_Ankle_B"),
)

NECK_JOINTS = ("Neck_Yaw", "Neck_Pitch")

# Linear transmission at the zero pose. Same constants as asimov_1_ankle_kinematics
# and the SDK: A = k_p * pitch - k_r * roll, B = -k_p * pitch - k_r * roll.
ANKLE_K_PITCH = 2.02
ANKLE_K_ROLL = 0.80

# Firmware limits on the pitch and roll it reads in a trajectory. The SDK refuses
# a target past these, so the packet is clamped before it is handed over.
ANKLE_PITCH_LIMIT_RAD = 0.35
ANKLE_ROLL_LIMIT_RAD = 0.1


def _index(names: tuple[str, ...], name: str) -> int:
    try:
        return names.index(name)
    except ValueError as error:
        raise ValueError(f"{name} is not in the joint list") from error


def clamp_ankle(pitch: float, roll: float) -> tuple[float, float]:
    """Pitch and roll inside the limits the firmware applies to a trajectory."""
    pitch = min(ANKLE_PITCH_LIMIT_RAD, max(-ANKLE_PITCH_LIMIT_RAD, pitch))
    roll = min(ANKLE_ROLL_LIMIT_RAD, max(-ANKLE_ROLL_LIMIT_RAD, roll))
    return pitch, roll


def ankle_motors(pitch: float, roll: float) -> tuple[float, float]:
    """Joint pitch and roll to motors A and B, after the firmware ankle limits."""
    pitch, roll = clamp_ankle(pitch, roll)
    motor_a = ANKLE_K_PITCH * pitch - ANKLE_K_ROLL * roll
    motor_b = -ANKLE_K_PITCH * pitch - ANKLE_K_ROLL * roll
    return motor_a, motor_b


def ankle_joints(motor_a: float, motor_b: float) -> tuple[float, float]:
    """Motors A and B to the pitch and roll the policy was trained on.

    pitch = (A - B) / (2 k_p), roll = -(A + B) / (2 k_r). That is the inverse of
    ``ankle_motors`` inside the firmware limits, and the conversion the SDK docs give
    for holding a reported ankle.
    """
    pitch = (motor_a - motor_b) / (2.0 * ANKLE_K_PITCH)
    roll = -(motor_a + motor_b) / (2.0 * ANKLE_K_ROLL)
    return pitch, roll


def _as_vector(name: str, values, size: int) -> tuple[float, ...]:
    if values is None:
        raise ValueError(f"{name} is missing")
    try:
        vector = tuple(float(value) for value in values)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be {size} finite floats") from error
    if len(vector) != size or not all(value == value and abs(value) != float("inf") for value in vector):
        raise ValueError(f"{name} must be {size} finite floats")
    return vector


def policy_joint_state(firmware_pos, firmware_vel=None) -> tuple[tuple[float, ...], tuple[float, ...] | None]:
    """Firmware motor vectors to policy-order joint position and, when given, velocity.

    Ankle motors become pitch and roll. Neck joints are dropped. A missing velocity
    stays missing; it is not filled with zeros.
    """
    position = _as_vector("joint position", firmware_pos, len(FIRMWARE_JOINTS))
    velocity = None if firmware_vel is None else _as_vector("joint velocity", firmware_vel, len(FIRMWARE_JOINTS))
    policy_pos = [0.0] * len(POLICY_JOINTS)
    policy_vel = None if velocity is None else [0.0] * len(POLICY_JOINTS)
    for policy_name, firmware_name in DIRECT_JOINTS.items():
        src = _index(FIRMWARE_JOINTS, firmware_name)
        dst = _index(POLICY_JOINTS, policy_name)
        policy_pos[dst] = position[src]
        if policy_vel is not None:
            policy_vel[dst] = velocity[src]
    for pitch_name, roll_name, motor_a, motor_b in ANKLE_PAIRS:
        a = _index(FIRMWARE_JOINTS, motor_a)
        b = _index(FIRMWARE_JOINTS, motor_b)
        pitch, roll = ankle_joints(position[a], position[b])
        policy_pos[_index(POLICY_JOINTS, pitch_name)] = pitch
        policy_pos[_index(POLICY_JOINTS, roll_name)] = roll
        if policy_vel is not None and velocity is not None:
            pitch_vel, roll_vel = ankle_joints(velocity[a], velocity[b])
            policy_vel[_index(POLICY_JOINTS, pitch_name)] = pitch_vel
            policy_vel[_index(POLICY_JOINTS, roll_name)] = roll_vel
    return tuple(policy_pos), None if policy_vel is None else tuple(policy_vel)


def neck_hold(firmware_pos) -> tuple[float, float]:
    """Neck yaw and neck pitch from a firmware-order position sample."""
    position = _as_vector("joint position", firmware_pos, len(FIRMWARE_JOINTS))
    return tuple(position[_index(FIRMWARE_JOINTS, name)] for name in NECK_JOINTS)


def firmware_positions(policy_pos, neck: tuple[float, float]) -> tuple[float, ...]:
    """Policy joint targets plus a neck hold to 25 motor-frame trajectory positions.

    The result is the frame ``Robot.trajectory`` takes. Ankle pitch and roll are
    converted to motors A and B, and clamped to the firmware ankle limits first.
    """
    position = _as_vector("policy position", policy_pos, len(POLICY_JOINTS))
    hold = _as_vector("neck hold", neck, len(NECK_JOINTS))
    out = [0.0] * len(FIRMWARE_JOINTS)
    for policy_name, firmware_name in DIRECT_JOINTS.items():
        out[_index(FIRMWARE_JOINTS, firmware_name)] = position[_index(POLICY_JOINTS, policy_name)]
    for pitch_name, roll_name, motor_a, motor_b in ANKLE_PAIRS:
        motors = ankle_motors(
            position[_index(POLICY_JOINTS, pitch_name)],
            position[_index(POLICY_JOINTS, roll_name)],
        )
        out[_index(FIRMWARE_JOINTS, motor_a)] = motors[0]
        out[_index(FIRMWARE_JOINTS, motor_b)] = motors[1]
    for name, value in zip(NECK_JOINTS, hold):
        out[_index(FIRMWARE_JOINTS, name)] = value
    return tuple(out)
