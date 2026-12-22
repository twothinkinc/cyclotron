"""50 Hz policy loop. One trajectory setpoint per policy step.

The stock task trains at ``sim.dt`` 0.005 s and decimation 4, which is 50 Hz.
Asimov Edge damps a trajectory two seconds after the last setpoint, so this loop
keeps publishing the held targets even when the operator command has timed out
to zero. A zero command is a balance-in-place request, not a damp.
"""

from __future__ import annotations

import sys
import time

import numpy as np

from .bundle import PolicyBundle
from .command import UdpJson, VelocityCommand
from .io import RobotState, StepResult, TrajectoryCommand
from .joints import FIRMWARE_JOINTS, firmware_positions, neck_hold, policy_joint_state
from .observe import ACTION_DIM, OBS_DIM, observation
from .policy import Actor


def _command(positions: tuple[float, ...]) -> TrajectoryCommand:
    if len(positions) != len(FIRMWARE_JOINTS):
        raise ValueError("trajectory positions are not the 25 firmware actuators")
    return TrajectoryCommand(positions=tuple(float(value) for value in positions))


class LocomotionLoop:
    def __init__(self, bundle: PolicyBundle, actor: Actor, *, command_timeout_s: float):
        if actor.obs_dim != OBS_DIM or actor.action_dim != ACTION_DIM:
            raise ValueError("actor width does not match the stock velocity policy")
        self.bundle = bundle
        self.actor = actor
        self.commands = VelocityCommand(command_timeout_s)
        self._raw = np.zeros(ACTION_DIM, dtype=np.float32)
        self._evaluated = False
        self._neck = (0.0, 0.0)
        self._neck_latched = False
        self._positions = firmware_positions(bundle.default_position, self._neck)
        self._estop = False
        self._reason = None

    def held_command(self) -> TrajectoryCommand:
        return _command(self._positions)

    def clear_estop(self) -> None:
        """Drop the latch. A still-true fault on the next sample latches again."""
        self.commands.clear_request()
        self._estop = False
        self._reason = None

    def _hold(self, reason: str, *, latched: bool) -> StepResult:
        if latched:
            self._estop = True
            self._reason = reason
        return StepResult(self.held_command(), False, True, self._estop, reason)

    def step(self, state: RobotState, now: float) -> StepResult:
        """One policy tick. Does not publish and does not sleep."""
        if not isinstance(state, RobotState):
            raise TypeError("step requires a RobotState")
        if self.commands.estop_request:
            return self._hold("estop requested", latched=True)
        if self._estop:
            return self._hold(self._reason or "estop latched", latched=True)
        if state.joint_pos is None:
            return self._hold(state.note or "joint position missing", latched=False)
        if state.joint_names is None or tuple(state.joint_names) != FIRMWARE_JOINTS:
            return self._hold("joint names are not the Asimov 1 firmware order", latched=False)
        if state.joint_vel is None or state.projected_gravity is None or state.base_ang_vel_b is None:
            return self._hold("IMU or joint velocity missing", latched=False)
        try:
            policy_pos, policy_vel = policy_joint_state(state.joint_pos, state.joint_vel)
            if not self._neck_latched:
                self._neck = neck_hold(state.joint_pos)
                self._neck_latched = True
            features = observation(
                policy_pos,
                policy_vel,
                state.projected_gravity,
                state.base_ang_vel_b,
                self.commands.velocity(now),
                self._raw if self._evaluated else np.zeros(ACTION_DIM, dtype=np.float32),
                self.bundle.default_position,
            )
            raw = self.actor.forward(features)
            target = self.bundle.targets(raw)
            positions = firmware_positions(target, self._neck)
        except ValueError as error:
            return self._hold(str(error), latched=False)
        self._raw = np.array(raw, dtype=np.float32, copy=True)
        self._evaluated = True
        self._positions = positions
        return StepResult(_command(positions), True, False, False, None)

    def run(self, io, *, command_host: str, command_port: int) -> None:
        """Read the operator socket and the robot, step, and publish, at the policy rate.

        ``io.read_state`` and ``io.publish`` are the SDK boundary. This method does
        not import menlo-sdk.
        """
        commands = UdpJson(command_host, command_port)
        last_reason = None
        publish_error = None
        try:
            next_tick = time.monotonic()
            while True:
                now = time.monotonic()
                for packet in commands.poll():
                    self.commands.update_packet(packet, now)
                try:
                    state = io.read_state()
                except Exception as error:
                    state = RobotState(note=str(error))
                result = self.step(state, now)
                if result.reason != last_reason and result.reason:
                    print(result.reason, file=sys.stderr, flush=True)
                    last_reason = result.reason
                elif result.reason is None:
                    last_reason = None
                try:
                    io.publish(result.command)
                    publish_error = None
                except Exception as error:
                    text = str(error)
                    if text != publish_error:
                        print(text, file=sys.stderr, flush=True)
                        publish_error = text
                next_tick += self.bundle.policy_period_s
                delay = next_tick - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_tick = time.monotonic()
        finally:
            commands.close()
