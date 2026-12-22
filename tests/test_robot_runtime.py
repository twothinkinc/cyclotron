"""On-robot Asimov runtime, without a robot and without a GPU."""

from __future__ import annotations

import ast
import json
import socket
from pathlib import Path

import numpy as np
import pytest
import yaml

from cyclotron.robot_runtime.bundle import (
    ACTION_SCALE_ANKLE_ROLL,
    ACTION_SCALE_DEFAULT,
    ANKLE_ROLL_CLIP,
    DECIMATION,
    SIM_DT,
    action_clip,
    action_scale,
    clamp_command,
    decode_action,
    default_pose,
    gains,
    load_bundle,
)
from cyclotron.robot_runtime.command import UdpJson, VelocityCommand
from cyclotron.robot_runtime.io import RobotState, TrajectoryCommand
from cyclotron.robot_runtime.joints import (
    ANKLE_K_PITCH,
    ANKLE_K_ROLL,
    FIRMWARE_JOINTS,
    POLICY_JOINTS,
    ankle_joints,
    ankle_motors,
    firmware_positions,
)
from cyclotron.robot_runtime.observe import (
    ACTION_DIM,
    OBS_DIM,
    SLOT_0_1,
    SLOT_2_3,
    SLOT_4_5,
    TERM_NAMES,
    observation,
)
from cyclotron.robot_runtime.policy import Actor
from cyclotron.robot_runtime.runtime import LocomotionLoop
from cyclotron.robot_runtime.sdk_menlo import MenloRobotIO

ROOT = Path(__file__).resolve().parents[1]
ROBOT_PY = ROOT / "source/cyclotron/cyclotron/assets/robots/asimov_1.py"
KINEMATICS_PY = ROOT / "source/cyclotron/cyclotron/assets/robots/asimov_1_ankle_kinematics.py"
TASK_PY = ROOT / "source/cyclotron/cyclotron/tasks/locomotion/velocity_env_cfg.py"


def _assigned(path: Path, name: str):
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return ast.literal_eval(node.value)
    raise AssertionError(f"{name} is not assigned in {path}")


def _actuators(parallel: bool) -> dict:
    delayed = "isaaclab.actuators.actuator_pd:DelayedPDActuator"
    groups = {
        "hip_pitch": {
            "class_type": delayed,
            "joint_names_expr": [".*_hip_pitch_joint"],
            "stiffness": 150.0,
            "damping": 5.0,
        },
        "hip_roll": {
            "class_type": delayed,
            "joint_names_expr": [".*_hip_roll_joint"],
            "stiffness": 150.0,
            "damping": 5.0,
        },
        "hip_yaw": {
            "class_type": delayed,
            "joint_names_expr": [".*_hip_yaw_joint"],
            "stiffness": 150.0,
            "damping": 5.0,
        },
        "knee": {"class_type": delayed, "joint_names_expr": [".*_knee_joint"], "stiffness": 150.0, "damping": 5.0},
        "waist": {"class_type": delayed, "joint_names_expr": ["waist_yaw_joint"], "stiffness": 65.0, "damping": 5.0},
        "shoulder_pitch": {
            "class_type": delayed,
            "joint_names_expr": [".*_shoulder_pitch_joint"],
            "stiffness": 57.0,
            "damping": 5.0,
        },
        "shoulder_roll": {
            "class_type": delayed,
            "joint_names_expr": [".*_shoulder_roll_joint"],
            "stiffness": 86.0,
            "damping": 5.0,
        },
        "shoulder_yaw": {
            "class_type": delayed,
            "joint_names_expr": [".*_shoulder_yaw_joint"],
            "stiffness": 96.0,
            "damping": 5.0,
        },
        "elbow_wrist": {
            "class_type": delayed,
            "joint_names_expr": [".*_elbow_joint", ".*_wrist_yaw_joint"],
            "stiffness": 40.0,
            "damping": 2.0,
        },
    }
    if parallel:
        groups["ankle"] = {
            "class_type": "cyclotron.assets.robots.asimov_1_ankle_actuator:ParallelAnkleActuator",
            "joint_names_expr": [".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            "stiffness": 27.5,
            "damping": 1.25,
        }
    else:
        groups["ankle_pitch"] = {
            "class_type": delayed,
            "joint_names_expr": [".*_ankle_pitch_joint"],
            "stiffness": 224.42,
            "damping": 10.201,
        }
        groups["ankle_roll"] = {
            "class_type": delayed,
            "joint_names_expr": [".*_ankle_roll_joint"],
            "stiffness": 35.20,
            "damping": 1.600,
        }
    return groups


def _standing_patterns() -> dict:
    return {
        "left_hip_pitch_joint": -0.15,
        "right_hip_pitch_joint": 0.15,
        ".*_hip_roll_joint": 0.0,
        ".*_hip_yaw_joint": 0.0,
        "left_knee_joint": 0.45,
        "right_knee_joint": -0.45,
        "left_ankle_pitch_joint": -0.30,
        "right_ankle_pitch_joint": 0.30,
        ".*_ankle_roll_joint": 0.0,
        "waist_yaw_joint": 0.0,
        "left_shoulder_pitch_joint": -0.25,
        "right_shoulder_pitch_joint": 0.25,
        "left_shoulder_roll_joint": -0.05,
        "right_shoulder_roll_joint": 0.05,
        ".*_shoulder_yaw_joint": 0.0,
        "left_elbow_joint": 0.40,
        "right_elbow_joint": -0.40,
        ".*_wrist_yaw_joint": 0.0,
    }


def _delayed(quantity: str, low: int, high: int, scale=None) -> dict:
    term = {
        "func": "cyclotron.tasks.locomotion.mdp.observations:delayed_obs",
        "params": {"quantity": quantity, "min_lag": low, "max_lag": high},
    }
    if scale is not None:
        term["scale"] = scale
    return term


def _joint_term(func: str, names: tuple[str, ...], scale: float) -> dict:
    return {
        "func": f"isaaclab.envs.mdp:{func}",
        "params": {"asset_cfg": {"joint_names": list(names)}},
        "scale": scale,
    }


def env_document(parallel: bool = False) -> dict:
    return {
        "sim": {"dt": SIM_DT},
        "decimation": DECIMATION,
        "scene": {"robot": {"init_state": {"joint_pos": _standing_patterns()}, "actuators": _actuators(parallel)}},
        "observations": {
            "policy": {
                "enable_corruption": True,
                "concatenate_terms": True,
                "base_ang_vel": _delayed("base_ang_vel", 0, 1, 0.25),
                "projected_gravity": _delayed("projected_gravity", 0, 2),
                "command": {"func": "isaaclab.envs.mdp:generated_commands", "params": {"command_name": "twist"}},
                "joint_pos_slot01": _joint_term("joint_pos_rel", SLOT_0_1, 1.0),
                "joint_pos_slot23": _joint_term("joint_pos_rel", SLOT_2_3, 1.0),
                "joint_pos_slot45": _joint_term("joint_pos_rel", SLOT_4_5, 1.0),
                "joint_vel_slot01": _joint_term("joint_vel_rel", SLOT_0_1, 0.1),
                "joint_vel_slot23": _joint_term("joint_vel_rel", SLOT_2_3, 0.1),
                "joint_vel_slot45": _joint_term("joint_vel_rel", SLOT_4_5, 0.1),
                "actions": {"func": "isaaclab.envs.mdp:last_action"},
            }
        },
        "actions": {
            "joint_pos": {
                "joint_names": list(POLICY_JOINTS),
                "use_default_offset": True,
                "preserve_order": True,
                "scale": action_scale(),
                "clip": {".*_ankle_roll_joint": list(ANKLE_ROLL_CLIP)},
            }
        },
    }


def metadata(parallel: bool = False) -> dict[str, str]:
    pose = [default_pose()[name] for name in POLICY_JOINTS]
    scale = [action_scale()[name] for name in POLICY_JOINTS]
    table = gains(parallel)
    clip = []
    for name in POLICY_JOINTS:
        pair = action_clip()[name]
        clip.append([None, None] if pair is None else [pair[0], pair[1]])
    return {
        "deploy_metadata_version": "1",
        "joint_names": json.dumps(list(POLICY_JOINTS)),
        "observation_names": json.dumps(list(TERM_NAMES)),
        "obs_dim": str(OBS_DIM),
        "action_dim": str(ACTION_DIM),
        "raw_action_clip": json.dumps(None),
        "action_scale": json.dumps(scale),
        "action_offset": json.dumps(pose),
        "action_clip": json.dumps(clip),
        "joint_stiffness": json.dumps([table[name][0] for name in POLICY_JOINTS]),
        "joint_damping": json.dumps([table[name][1] for name in POLICY_JOINTS]),
        "sim_dt": repr(float(SIM_DT)),
        "decimation": str(DECIMATION),
        "policy_rate_hz": repr(1.0 / (float(SIM_DT) * DECIMATION)),
    }


def write_onnx(path: Path, props: dict[str, str], pick: tuple[int, int] | None = None) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    weight = np.zeros((OBS_DIM, ACTION_DIM), np.float32)
    if pick is not None:
        weight[pick] = 1.0
    graph = helper.make_graph(
        [helper.make_node("Gemm", ["obs", "W"], ["actions"])],
        "policy",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, OBS_DIM])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, ACTION_DIM])],
        [numpy_helper.from_array(weight, "W")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    for key, value in props.items():
        entry = model.metadata_props.add()
        entry.key = key
        entry.value = value
    onnx.save(model, path)


def write_export(directory: Path, parallel: bool = False, props: dict[str, str] | None = None, pick=None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "env.yaml").write_text(yaml.safe_dump(env_document(parallel), sort_keys=False))
    path = directory / "policy.onnx"
    write_onnx(path, metadata(parallel) if props is None else props, pick)
    return path


def standing_state(neck=(0.0, 0.0)) -> RobotState:
    pose = [default_pose()[name] for name in POLICY_JOINTS]
    positions = firmware_positions(pose, neck)
    return RobotState(
        joint_pos=positions,
        joint_vel=tuple(0.0 for _ in positions),
        projected_gravity=(0.0, 0.0, -1.0),
        base_ang_vel_b=(0.0, 0.0, 0.0),
        joint_names=FIRMWARE_JOINTS,
    )


def test_policy_joint_order_matches_the_robot_and_the_task():
    assert _assigned(ROBOT_PY, "ASIMOV_1_JOINT_NAMES") == list(POLICY_JOINTS)
    assert _assigned(TASK_PY, "SLOT_0_1") == SLOT_0_1
    assert _assigned(TASK_PY, "SLOT_2_3") == SLOT_2_3
    assert _assigned(TASK_PY, "SLOT_4_5") == SLOT_4_5
    assert _assigned(KINEMATICS_PY, "K_PITCH") == ANKLE_K_PITCH
    assert _assigned(KINEMATICS_PY, "K_ROLL") == ANKLE_K_ROLL
    robot = ROBOT_PY.read_text()
    task = TASK_PY.read_text()
    assert "ASIMOV_1_ACTION_SCALE = 0.25" in robot
    assert "ASIMOV_1_ANKLE_MOTOR_KP = 27.5" in robot
    assert "ASIMOV_1_ANKLE_MOTOR_KD = 1.25" in robot
    assert "stiffness=224.42" in robot and "damping=10.201" in robot
    assert "stiffness=35.20" in robot and "damping=1.600" in robot
    assert "self.decimation = 4" in task and "self.sim.dt = 0.005" in task
    assert "lin_vel_x=(-0.6, 0.8)" in task
    assert "lin_vel_y=(-0.5, 0.5)" in task
    assert "ang_vel_z=(-0.8, 0.8)" in task
    assert ACTION_SCALE_DEFAULT == 0.25 and ACTION_SCALE_ANKLE_ROLL == 0.08
    assert len(POLICY_JOINTS) == 23 and len(FIRMWARE_JOINTS) == 25
    assert OBS_DIM == 78 and ACTION_DIM == 23


def test_ankle_conversion_matches_the_firmware_linear_map():
    motor_a, motor_b = ankle_motors(0.2, -0.05)
    assert ankle_joints(motor_a, motor_b) == pytest.approx((0.2, -0.05))
    # Past the firmware limits the packet is clamped, which is what the SDK would refuse otherwise.
    motor_a, motor_b = ankle_motors(1.0, 0.5)
    assert ankle_joints(motor_a, motor_b) == pytest.approx((0.35, 0.1))


def test_firmware_packet_keeps_arms_and_ankles_in_firmware_order():
    pose = [default_pose()[name] for name in POLICY_JOINTS]
    pose[POLICY_JOINTS.index("right_shoulder_pitch_joint")] = 0.5
    packet = firmware_positions(pose, (0.11, -0.22))
    assert len(packet) == 25
    assert packet[0] == pytest.approx(-0.15)  # L_Hip_Pitch
    assert packet[6] == pytest.approx(0.15)  # R_Hip_Pitch
    assert packet[12] == pytest.approx(-0.25)  # L_Shoulder_Pitch, not the right arm
    assert packet[17] == pytest.approx(0.5)  # R_Shoulder_Pitch
    assert packet[22] == pytest.approx(0.0)  # Waist_Yaw
    assert packet[23:] == pytest.approx((0.11, -0.22))
    motor_a, motor_b = ankle_motors(-0.30, 0.0)
    assert packet[4:6] == pytest.approx((motor_a, motor_b))
    motor_a, motor_b = ankle_motors(0.30, 0.0)
    assert packet[10:12] == pytest.approx((motor_a, motor_b))


def test_observation_is_78_and_places_gravity_command_and_slots():
    standing = [default_pose()[name] for name in POLICY_JOINTS]
    pose = np.array(standing)
    pose[POLICY_JOINTS.index("waist_yaw_joint")] = 0.2
    obs = observation(pose, np.zeros(23), (0.0, 0.0, -1.0), np.zeros(3), (0.3, -0.1, 0.2), np.zeros(23), standing)
    assert obs.shape == (OBS_DIM,)
    assert obs.dtype == np.float32
    assert obs[5] == pytest.approx(-1.0)  # projected gravity z, after 3 angular-velocity values
    assert obs[6:9] == pytest.approx((0.3, -0.1, 0.2))
    # joint_pos_slot01 starts at index 9; waist is its 5th entry and is relative to 0.
    assert obs[13] == pytest.approx(0.2)
    assert obs[3:5] == pytest.approx((0.0, 0.0))
    vel = np.zeros(23)
    vel[POLICY_JOINTS.index("left_knee_joint")] = 1.0
    obs = observation(pose, vel, (0.0, 0.0, -1.0), np.zeros(3), np.zeros(3), np.zeros(23), standing)
    # joint_vel_slot23 starts at 3+3+3+9+8+6+9 = 41. Left knee is that slot's second joint, scaled by 0.1.
    assert obs[42] == pytest.approx(0.1)


def test_action_decode_uses_the_standing_pose_and_clips_ankle_roll():
    raw = np.zeros(ACTION_DIM)
    roll = POLICY_JOINTS.index("left_ankle_roll_joint")
    raw[roll] = 10.0
    target = decode_action(raw)
    assert target[POLICY_JOINTS.index("left_hip_pitch_joint")] == pytest.approx(-0.15)
    assert target[roll] == pytest.approx(0.09)
    assert clamp_command(5.0, -5.0, 5.0) == (0.8, -0.5, 0.8)


def test_operator_command_times_out_to_zero_and_clamps():
    command = VelocityCommand(0.5)
    assert command.velocity(0.0) == (0.0, 0.0, 0.0)
    command.update_packet({"vx": 5.0, "vy": -5.0, "yaw": 5.0}, now=1.0)
    assert command.velocity(1.0) == (0.8, -0.5, 0.8)
    command.update_packet({"vx": 0.3, "vy": -0.1, "yaw": 0.2}, now=1.2)
    assert command.velocity(1.2) == pytest.approx((0.3, -0.1, 0.2))
    command.update_packet({"vx": "fast", "vy": 0.0, "yaw": 0.0}, now=1.4)
    assert command.velocity(1.4) == pytest.approx((0.3, -0.1, 0.2))
    assert command.velocity(1.2 + 0.5) == pytest.approx((0.3, -0.1, 0.2))
    assert command.velocity(1.2 + 0.5 + 1e-6) == (0.0, 0.0, 0.0)
    command.update_packet({"estop": True}, now=3.0)
    assert command.estop_request is True
    assert command.velocity(3.0) == (0.0, 0.0, 0.0)


def test_udp_json_command_packet():
    server = UdpJson("127.0.0.1", 0)
    client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        client.sendto(b"not json", ("127.0.0.1", server.port))
        client.sendto(json.dumps({"vx": 0.3, "vy": -0.1, "yaw": 0.2}).encode(), ("127.0.0.1", server.port))
        packets = server.poll()
    finally:
        client.close()
        server.close()
    assert packets == [{"vx": 0.3, "vy": -0.1, "yaw": 0.2}]


def test_stock_export_is_accepted_and_a_swapped_joint_order_is_refused(tmp_path):
    path = write_export(tmp_path / "joint")
    bundle = load_bundle(str(path))
    assert bundle.parallel_ankle is False
    assert bundle.policy_period_s == pytest.approx(0.02)
    parallel = write_export(tmp_path / "parallel", parallel=True)
    assert load_bundle(str(parallel)).parallel_ankle is True

    swapped = metadata()
    names = json.loads(swapped["joint_names"])
    names[0], names[1] = names[1], names[0]
    swapped["joint_names"] = json.dumps(names)
    bad = write_export(tmp_path / "swapped", props=swapped)
    with pytest.raises(ValueError, match="joint_names"):
        load_bundle(str(bad))

    stiff = metadata()
    values = json.loads(stiff["joint_stiffness"])
    values[0] = 1.0
    stiff["joint_stiffness"] = json.dumps(values)
    refused = write_export(tmp_path / "gains", props=stiff)
    with pytest.raises(ValueError, match="joint_stiffness"):
        load_bundle(str(refused))


def test_python_tuple_env_yaml_still_matches(tmp_path):
    document = env_document()
    text = yaml.safe_dump(document, sort_keys=False).replace(
        "clip:\n      .*_ankle_roll_joint:\n      - -0.09\n      - 0.09\n",
        "clip:\n      .*_ankle_roll_joint: !!python/tuple\n      - -0.09\n      - 0.09\n",
    )
    folder = tmp_path / "tuples"
    folder.mkdir()
    (folder / "env.yaml").write_text(text)
    write_onnx(folder / "policy.onnx", metadata())
    assert load_bundle(str(folder / "policy.onnx")).policy_period_s == pytest.approx(0.02)


def test_step_sends_a_firmware_order_trajectory_and_times_the_command_out(tmp_path):
    path = write_export(tmp_path, pick=(6, 0))
    loop = LocomotionLoop(load_bundle(str(path)), Actor(str(path), OBS_DIM, ACTION_DIM), command_timeout_s=0.5)
    loop.commands.update_packet({"vx": 0.4, "vy": 0.0, "yaw": 0.0}, now=10.0)
    result = loop.step(standing_state((0.11, -0.22)), now=10.0)
    assert result.evaluated and not result.held
    assert result.command.mode == "move"
    assert result.command.command_control == "trajectory"
    assert result.command.kp is None and result.command.kd is None
    # The network copies observation vx into action 0, so the left hip moves off the standing pose by scale * 0.4.
    assert result.command.positions[0] == pytest.approx(-0.15 + 0.25 * 0.4)
    assert result.command.positions[12] == pytest.approx(-0.25)
    assert result.command.positions[17] == pytest.approx(0.25)
    assert result.command.positions[23:] == pytest.approx((0.11, -0.22))
    motor_a, motor_b = ankle_motors(-0.30, 0.0)
    assert result.command.positions[4:6] == pytest.approx((motor_a, motor_b))

    stopped = loop.step(standing_state((0.11, -0.22)), now=10.0 + 0.5 + 1e-6)
    assert stopped.evaluated
    assert stopped.command.positions[0] == pytest.approx(-0.15)

    loop.commands.update_packet({"estop": True, "vx": 0.4, "vy": 0.0, "yaw": 0.0}, now=12.0)
    held = loop.step(standing_state(), now=12.0)
    assert held.estop_latched and held.held
    assert held.command.positions == stopped.command.positions


def test_step_holds_when_the_joint_names_are_not_the_firmware_order(tmp_path):
    path = write_export(tmp_path)
    loop = LocomotionLoop(load_bundle(str(path)), Actor(str(path), OBS_DIM, ACTION_DIM), command_timeout_s=0.5)
    state = standing_state()
    state = RobotState(
        joint_pos=state.joint_pos,
        joint_vel=state.joint_vel,
        projected_gravity=state.projected_gravity,
        base_ang_vel_b=state.base_ang_vel_b,
        joint_names=tuple(reversed(FIRMWARE_JOINTS)),
    )
    result = loop.step(state, now=1.0)
    assert result.held and not result.evaluated
    assert "joint names" in result.reason
    assert result.command.positions[0] == pytest.approx(-0.15)


def test_importing_the_runtime_does_not_import_the_sdk():
    import sys

    import cyclotron.robot_runtime as robot_runtime

    assert robot_runtime.LocomotionLoop is LocomotionLoop
    assert not any(name == "menlo" or name.startswith("menlo.") for name in sys.modules)


def test_sdk_boundary_refuses_to_override_gains():
    io = MenloRobotIO("127.0.0.1")
    with pytest.raises(ValueError, match="firmware gain"):
        io.publish(
            TrajectoryCommand(
                positions=tuple(range(25)), kp=tuple(1.0 for _ in range(25)), kd=tuple(1.0 for _ in range(25))
            )
        )
