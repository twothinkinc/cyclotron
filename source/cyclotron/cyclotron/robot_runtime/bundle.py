"""Load an exported Asimov velocity policy and refuse it unless it matches this runtime.

``docs/export.md`` is the rule: the ONNX metadata is a handshake, not configuration.
The observation recipe, action affine, standing pose, gains and policy rate below
are this runtime's own settings, taken from the stock Asimov 1 velocity task. A
file that disagrees with them is not loaded. ``env.yaml`` beside ``policy.onnx``
has to describe the same settings; it does not get to replace them.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass

import numpy as np
import yaml

from .joints import POLICY_JOINTS
from .observe import (
    ACTION_DIM,
    ANG_VEL_SCALE,
    JOINT_VEL_SCALE,
    OBS_DIM,
    SLOT_0_1,
    SLOT_2_3,
    SLOT_4_5,
    TERM_NAMES,
)

SIM_DT = 0.005
DECIMATION = 4
POLICY_PERIOD_S = SIM_DT * DECIMATION

# Training command ranges in velocity_env_cfg.CommandsCfg. Body frame, unscaled.
COMMAND_LIMITS = ((-0.6, 0.8), (-0.5, 0.5), (-0.8, 0.8))

ACTION_SCALE_DEFAULT = 0.25
ACTION_SCALE_ANKLE_ROLL = 0.08
ANKLE_ROLL_CLIP = (-0.09, 0.09)

# Joint-space PD from ASIMOV_1_ACTUATORS, and the parallel-ankle task's motor gains
# (ASIMOV_1_ANKLE_MOTOR_KP / KD) which export records in the ankle slots.
_JOINT_PD_ANKLE = {"pitch": (224.42, 10.201), "roll": (35.20, 1.600)}
_PARALLEL_ANKLE = {"pitch": (27.5, 1.25), "roll": (27.5, 1.25)}

_GROUP_KEYS = {
    "enable_corruption",
    "concatenate_terms",
    "concatenate_dim",
    "history_length",
    "flatten_history_dim",
    "history_order",
}

_JOINT_TERMS = {
    "joint_pos_slot01": SLOT_0_1,
    "joint_pos_slot23": SLOT_2_3,
    "joint_pos_slot45": SLOT_4_5,
    "joint_vel_slot01": SLOT_0_1,
    "joint_vel_slot23": SLOT_2_3,
    "joint_vel_slot45": SLOT_4_5,
}

_DELAYS = {
    "base_ang_vel": ("base_ang_vel", 0, 1),
    "projected_gravity": ("projected_gravity", 0, 2),
}


class _Loader(yaml.SafeLoader):
    """env.yaml carries Python tags. Tuples become lists; other tags become plain data."""


_Loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda loader, node: loader.construct_sequence(node))
_Loader.add_multi_constructor(
    "tag:yaml.org,2002:python/",
    lambda loader, suffix, node: (
        loader.construct_sequence(node)
        if isinstance(node, yaml.SequenceNode)
        else loader.construct_mapping(node) if isinstance(node, yaml.MappingNode) else loader.construct_scalar(node)
    ),
)


def _close(left, right) -> bool:
    if left is None or right is None:
        return left is right
    return math.isclose(float(left), float(right), rel_tol=1e-5, abs_tol=1e-6)


def default_pose() -> dict[str, float]:
    """Standing joint pose from ``ASIMOV_1_STANDING_INIT_STATE``, one value per policy joint."""
    pose = {name: 0.0 for name in POLICY_JOINTS}
    pose.update(
        {
            "left_hip_pitch_joint": -0.15,
            "right_hip_pitch_joint": 0.15,
            "left_knee_joint": 0.45,
            "right_knee_joint": -0.45,
            "left_ankle_pitch_joint": -0.30,
            "right_ankle_pitch_joint": 0.30,
            "left_shoulder_pitch_joint": -0.25,
            "right_shoulder_pitch_joint": 0.25,
            "left_shoulder_roll_joint": -0.05,
            "right_shoulder_roll_joint": 0.05,
            "left_elbow_joint": 0.40,
            "right_elbow_joint": -0.40,
        }
    )
    return pose


def action_scale() -> dict[str, float]:
    return {
        name: ACTION_SCALE_ANKLE_ROLL if name.endswith("ankle_roll_joint") else ACTION_SCALE_DEFAULT
        for name in POLICY_JOINTS
    }


def action_clip() -> dict[str, tuple[float, float] | None]:
    return {name: ANKLE_ROLL_CLIP if name.endswith("ankle_roll_joint") else None for name in POLICY_JOINTS}


def gains(parallel_ankle: bool) -> dict[str, tuple[float, float]]:
    """``(stiffness, damping)`` per policy joint for one of the two stock actuator models."""
    ankles = _PARALLEL_ANKLE if parallel_ankle else _JOINT_PD_ANKLE
    table = {}
    for name in POLICY_JOINTS:
        if name.endswith("_hip_pitch_joint") or name.endswith("_hip_roll_joint") or name.endswith("_hip_yaw_joint"):
            table[name] = (150.0, 5.0)
        elif name.endswith("_knee_joint"):
            table[name] = (150.0, 5.0)
        elif name.endswith("_ankle_pitch_joint"):
            table[name] = ankles["pitch"]
        elif name.endswith("_ankle_roll_joint"):
            table[name] = ankles["roll"]
        elif name == "waist_yaw_joint":
            table[name] = (65.0, 5.0)
        elif name.endswith("_shoulder_pitch_joint"):
            table[name] = (57.0, 5.0)
        elif name.endswith("_shoulder_roll_joint"):
            table[name] = (86.0, 5.0)
        elif name.endswith("_shoulder_yaw_joint"):
            table[name] = (96.0, 5.0)
        elif name.endswith("_elbow_joint") or name.endswith("_wrist_yaw_joint"):
            table[name] = (40.0, 2.0)
        else:
            raise RuntimeError(f"no owned gain for {name}")
    return table


def _column(table: dict, index: int) -> list[float]:
    return [table[name][index] for name in POLICY_JOINTS]


def decode_action(raw_action, parallel_ankle: bool = False) -> np.ndarray:
    """Position targets in policy joint order.

    ``target = raw * scale + standing pose``, then the ankle-roll clip. There is no
    raw-action clip on the stock task (``clip_actions`` is unset). ``parallel_ankle``
    does not change the affine; it is accepted so callers can pass the bundle flag.
    """
    del parallel_ankle
    raw = np.asarray(raw_action, dtype=np.float64).reshape(-1)
    if raw.shape != (ACTION_DIM,) or not np.isfinite(raw).all():
        raise ValueError("raw action must be 23 finite floats")
    scale = np.array([action_scale()[name] for name in POLICY_JOINTS], dtype=np.float64)
    offset = np.array([default_pose()[name] for name in POLICY_JOINTS], dtype=np.float64)
    target = raw * scale + offset
    for index, name in enumerate(POLICY_JOINTS):
        clip = action_clip()[name]
        if clip is not None:
            target[index] = min(clip[1], max(clip[0], target[index]))
    return target


def clamp_command(vx: float, vy: float, yaw: float) -> tuple[float, float, float]:
    """Clamp a body-frame command to the ranges the stock task samples. No extra scale."""
    limits = COMMAND_LIMITS
    values = (vx, vy, yaw)
    return tuple(min(high, max(low, value)) for value, (low, high) in zip(values, limits))


@dataclass(frozen=True)
class PolicyBundle:
    """A policy the handshake accepted. Arrays are policy joint order."""

    path: str
    parallel_ankle: bool
    default_position: np.ndarray
    action_scale: np.ndarray
    policy_period_s: float

    def targets(self, raw_action) -> np.ndarray:
        return decode_action(raw_action, self.parallel_ankle)


def _func_name(value) -> str:
    text = str(value)
    if ":" in text:
        text = text.rsplit(":", 1)[-1]
    return text.rsplit(".", 1)[-1]


def _per_joint(value, names: list[str], what: str) -> dict[str, float]:
    if isinstance(value, dict):
        found = {}
        for name in names:
            matches = [float(item) for pattern, item in value.items() if re.fullmatch(str(pattern), name)]
            if len(matches) != 1:
                raise ValueError(f"{what}: {name} matched {len(matches)} entries")
            found[name] = matches[0]
        return found
    return {name: float(value) for name in names}


def _resolved_pose(patterns) -> dict[str, float]:
    pose = {}
    for name in POLICY_JOINTS:
        matches = [float(value) for pattern, value in patterns.items() if re.fullmatch(str(pattern), name)]
        if len(matches) != 1:
            raise ValueError(f"standing pose: {name} matched {len(matches)} entries")
        pose[name] = matches[0]
    return pose


def _actuator_gains(actuators: dict) -> tuple[dict[str, tuple[float, float]], bool]:
    found: dict[str, tuple[float, float]] = {}
    parallel = False
    known = {"DelayedPDActuator", "IdealPDActuator", "ParallelAnkleActuator"}
    for group, cfg in actuators.items():
        if not isinstance(cfg, dict) or "joint_names_expr" not in cfg:
            continue
        class_name = _func_name(cfg.get("class_type", "DelayedPDActuator"))
        if class_name not in known:
            raise ValueError(f"actuator group {group} uses {class_name}, which this runtime does not drive")
        names = [name for name in POLICY_JOINTS if any(re.fullmatch(expr, name) for expr in cfg["joint_names_expr"])]
        if not names:
            continue
        if class_name == "ParallelAnkleActuator":
            parallel = True
        stiffness = _per_joint(cfg.get("stiffness"), names, f"{group} stiffness")
        damping = _per_joint(cfg.get("damping"), names, f"{group} damping")
        for name in names:
            found[name] = (stiffness[name], damping[name])
    missing = [name for name in POLICY_JOINTS if name not in found]
    if missing:
        raise ValueError("env.yaml actuators do not cover " + ", ".join(missing))
    return found, parallel


def _term_problems(name: str, term: dict) -> list[str]:
    problems = []
    func = _func_name(term.get("func"))
    expected = {
        item[0]: item
        for item in (
            ("base_ang_vel", "delayed_obs", ANG_VEL_SCALE),
            ("projected_gravity", "delayed_obs", 1.0),
            ("command", "generated_commands", 1.0),
            ("joint_pos_slot01", "joint_pos_rel", 1.0),
            ("joint_pos_slot23", "joint_pos_rel", 1.0),
            ("joint_pos_slot45", "joint_pos_rel", 1.0),
            ("joint_vel_slot01", "joint_vel_rel", JOINT_VEL_SCALE),
            ("joint_vel_slot23", "joint_vel_rel", JOINT_VEL_SCALE),
            ("joint_vel_slot45", "joint_vel_rel", JOINT_VEL_SCALE),
            ("actions", "last_action", 1.0),
        )
    }[name]
    if func != expected[1]:
        problems.append(f"observation {name} func is {func}, expected {expected[1]}")
    scale = 1.0 if term.get("scale") is None else term.get("scale")
    if not _close(scale, expected[2]):
        problems.append(f"observation {name} scale is {scale}, expected {expected[2]}")
    if term.get("history_length") not in (None, 0):
        problems.append(f"observation {name} has history_length {term.get('history_length')}")
    if term.get("clip") is not None:
        problems.append(f"observation {name} is clipped")
    params = term.get("params") or {}
    if name in _DELAYS:
        quantity, low, high = _DELAYS[name]
        if (
            params.get("quantity") != quantity
            or int(params.get("min_lag", -1)) != low
            or int(params.get("max_lag", -1)) != high
        ):
            problems.append(f"observation {name} delay is not quantity {quantity} lag {low}..{high}")
    elif name == "command" and params.get("command_name") != "twist":
        problems.append("observation command is not the twist command")
    elif name in _JOINT_TERMS:
        joints = (params.get("asset_cfg") or {}).get("joint_names")
        if list(joints or []) != list(_JOINT_TERMS[name]):
            problems.append(f"observation {name} joints are not the trained slot")
    return problems


def _env_problems(env: dict) -> tuple[list[str], bool]:
    problems = []
    parallel = False
    try:
        if not _close(env["sim"]["dt"], SIM_DT):
            problems.append(f"sim.dt is {env['sim']['dt']}, expected {SIM_DT}")
        if int(env["decimation"]) != DECIMATION:
            problems.append(f"decimation is {env['decimation']}, expected {DECIMATION}")
    except (KeyError, TypeError, ValueError) as error:
        problems.append(f"sim.dt or decimation is missing ({error})")
    try:
        action = env["actions"]["joint_pos"]
        if list(action["joint_names"]) != list(POLICY_JOINTS):
            problems.append("actions.joint_pos.joint_names are not the trained joint order")
        if not action.get("use_default_offset") or not action.get("preserve_order"):
            problems.append("actions.joint_pos must use the default offset and preserve joint order")
        scale = _per_joint(action.get("scale"), list(POLICY_JOINTS), "action scale")
        for name, expected in action_scale().items():
            if not _close(scale[name], expected):
                problems.append(f"action scale for {name} is {scale[name]}, expected {expected}")
                break
        pose = _resolved_pose(env["scene"]["robot"]["init_state"]["joint_pos"])
        for name, expected in default_pose().items():
            if not _close(pose[name], expected):
                problems.append(f"standing pose for {name} is {pose[name]}, expected {expected}")
                break
        clip = action.get("clip") or {}
        for name in POLICY_JOINTS:
            matches = [pair for pattern, pair in clip.items() if re.fullmatch(str(pattern), name)]
            got = None if not matches else (float(matches[-1][0]), float(matches[-1][1]))
            if action_clip()[name] is None:
                if got is not None and got != (-float("inf"), float("inf")):
                    problems.append(f"action clip for {name} is {got}")
                    break
            elif got is None or not (_close(got[0], ANKLE_ROLL_CLIP[0]) and _close(got[1], ANKLE_ROLL_CLIP[1])):
                problems.append(f"action clip for {name} is {got}, expected {ANKLE_ROLL_CLIP}")
                break
        found, parallel = _actuator_gains(env["scene"]["robot"]["actuators"])
        for name, expected in gains(parallel).items():
            if not (_close(found[name][0], expected[0]) and _close(found[name][1], expected[1])):
                problems.append(f"gains for {name} are {found[name]}, expected {expected}")
                break
    except (KeyError, TypeError, ValueError) as error:
        problems.append(str(error))
    policy = (env.get("observations") or {}).get("policy")
    if not isinstance(policy, dict):
        problems.append("observations.policy is missing")
        return problems, parallel
    if policy.get("history_length") not in (None, 0):
        problems.append(f"observations.policy history_length is {policy.get('history_length')}")
    terms = [key for key, value in policy.items() if key not in _GROUP_KEYS and isinstance(value, dict)]
    if terms != list(TERM_NAMES):
        problems.append("observation terms are " + ", ".join(terms))
    for name in TERM_NAMES:
        if isinstance(policy.get(name), dict):
            problems.extend(_term_problems(name, policy[name]))
    return problems, parallel


def _parse_meta(value: str):
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return float(value) if value not in {"", "None"} else None


def _metadata_problems(metadata: dict[str, str], parallel: bool) -> list[str]:
    problems = []
    if metadata.get("deploy_metadata_version") != "1":
        problems.append("deploy_metadata_version is not 1")
        return problems
    try:
        if json.loads(metadata["joint_names"]) != list(POLICY_JOINTS):
            problems.append("metadata joint_names are not the trained joint order")
        if json.loads(metadata["observation_names"]) != list(TERM_NAMES):
            problems.append("metadata observation_names are not the trained terms")
        if int(float(metadata["obs_dim"])) != OBS_DIM or int(float(metadata["action_dim"])) != ACTION_DIM:
            problems.append(
                f"metadata dims are {metadata.get('obs_dim')} and {metadata.get('action_dim')}, expected {OBS_DIM} and {ACTION_DIM}"
            )
        if _parse_meta(metadata["raw_action_clip"]) is not None:
            problems.append("metadata raw_action_clip is set; the stock task does not clip raw actions")
        if int(metadata["decimation"]) != DECIMATION or not _close(_parse_meta(metadata["sim_dt"]), SIM_DT):
            problems.append("metadata sim_dt or decimation differs from the stock task")
        if not _close(_parse_meta(metadata["policy_rate_hz"]), 1.0 / POLICY_PERIOD_S):
            problems.append("metadata policy_rate_hz differs from the stock task")
        scale = json.loads(metadata["action_scale"])
        offset = json.loads(metadata["action_offset"])
        stiffness = json.loads(metadata["joint_stiffness"])
        damping = json.loads(metadata["joint_damping"])
        clip = json.loads(metadata["action_clip"])
        owned_scale = [action_scale()[name] for name in POLICY_JOINTS]
        owned_pose = [default_pose()[name] for name in POLICY_JOINTS]
        owned = gains(parallel)
        if len(scale) != ACTION_DIM or not all(_close(got, exp) for got, exp in zip(scale, owned_scale)):
            problems.append("metadata action_scale differs from the stock task")
        if len(offset) != ACTION_DIM or not all(_close(got, exp) for got, exp in zip(offset, owned_pose)):
            problems.append("metadata action_offset differs from the standing pose")
        if len(stiffness) != ACTION_DIM or not all(
            _close(got, owned[name][0]) for got, name in zip(stiffness, POLICY_JOINTS)
        ):
            problems.append("metadata joint_stiffness differs from the trained actuators")
        if len(damping) != ACTION_DIM or not all(
            _close(got, owned[name][1]) for got, name in zip(damping, POLICY_JOINTS)
        ):
            problems.append("metadata joint_damping differs from the trained actuators")
        if clip is None or len(clip) != ACTION_DIM:
            problems.append("metadata action_clip does not have one pair per joint")
        else:
            for name, pair in zip(POLICY_JOINTS, clip):
                expected = action_clip()[name]
                if expected is None:
                    if pair != [None, None] and pair is not None:
                        problems.append(f"metadata clips {name}")
                        break
                elif pair is None or not (_close(pair[0], expected[0]) and _close(pair[1], expected[1])):
                    problems.append(f"metadata clip for {name} is {pair}")
                    break
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        problems.append(f"deploy metadata is incomplete ({error})")
    return problems


def load_env(path: str) -> dict:
    with open(path) as handle:
        loaded = yaml.load(handle, Loader=_Loader)
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} is not an env.yaml mapping")
    return loaded


def metadata_map(onnx_path: str) -> dict[str, str]:
    import onnxruntime as ort

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    return dict(session.get_modelmeta().custom_metadata_map)


def load_bundle(onnx_path: str) -> PolicyBundle:
    """Read ``policy.onnx`` and the ``env.yaml`` next to it, or raise ``ValueError``.

    The graph is not configured from the metadata. Both files have to match the
    stock velocity contract, including which of the two ankle actuator models the
    run used.
    """
    onnx_path = os.path.abspath(onnx_path)
    env_path = os.path.join(os.path.dirname(onnx_path), "env.yaml")
    if not os.path.isfile(onnx_path):
        raise ValueError(f"policy not found: {onnx_path}")
    if not os.path.isfile(env_path):
        raise ValueError(f"no env.yaml next to {onnx_path}")
    problems, parallel = _env_problems(load_env(env_path))
    problems.extend(_metadata_problems(metadata_map(onnx_path), parallel))
    if problems:
        raise ValueError("refusing policy:\n" + "\n".join(problems))
    return PolicyBundle(
        path=onnx_path,
        parallel_ankle=parallel,
        default_position=np.array([default_pose()[name] for name in POLICY_JOINTS], dtype=np.float64),
        action_scale=np.array([action_scale()[name] for name in POLICY_JOINTS], dtype=np.float64),
        policy_period_s=POLICY_PERIOD_S,
    )
