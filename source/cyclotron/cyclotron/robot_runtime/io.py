"""Records the runtime exchanges with a robot. No SDK import."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RobotState:
    """One sample in firmware order.

    ``joint_pos`` and ``joint_vel`` are the 25 actuators ``RobotState`` reports,
    ankles as motors A and B. ``projected_gravity`` and ``base_ang_vel_b`` are the
    body-frame IMU quantities the stock policy reads. Leave a field None when the
    sample does not have it; the step holds instead of inventing a number.
    ``joint_names`` is the firmware name of each ``joint_pos`` entry. The step
    refuses a sample whose names are not ``FIRMWARE_JOINTS``.
    """

    joint_pos: tuple | None = None
    joint_vel: tuple | None = None
    projected_gravity: tuple | None = None
    base_ang_vel_b: tuple | None = None
    joint_names: tuple | None = None
    note: str | None = None


@dataclass(frozen=True)
class TrajectoryCommand:
    """One setpoint for ``Robot.trajectory``.

    ``positions`` has 25 values in firmware order, in the frame ``joint_pos``
    reports (ankle motors, not pitch and roll). ``mode`` is MOVE and
    ``command_control`` is the trajectory payload: this packet is joint targets,
    not a velocity for the firmware's own ONNX policy. ``kp`` and ``kd`` stay
    None so Asimov Edge keeps the firmware gain table. The export metadata is
    checked against the training gains before the loop starts; those joint-space
    numbers are not written onto the motors.
    """

    positions: tuple
    mode: str = "move"
    command_control: str = "trajectory"
    kp: tuple | None = None
    kd: tuple | None = None


@dataclass(frozen=True)
class StepResult:
    command: TrajectoryCommand
    evaluated: bool
    held: bool
    estop_latched: bool
    reason: str | None
