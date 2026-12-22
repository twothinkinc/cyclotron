"""menlo-sdk boundary. Imported only when a process is connecting to a robot."""

from __future__ import annotations

from .io import RobotState, TrajectoryCommand
from .joints import FIRMWARE_JOINTS


class MenloRobotIO:
    """Read ``Robot.get_state`` and send one ``Robot.trajectory`` setpoint.

    The trajectory is joint targets in firmware order. It turns the firmware's
    own walking policy off; this process is the policy. Gains are left unset so
    the firmware gain table stays in place.
    """

    def __init__(self, host: str):
        self.host = host
        self._robot = None
        self._context = None

    def __enter__(self):
        from menlo.asimov import ConnectionConfig, Robot, UdpConfig

        self._context = Robot(ConnectionConfig(udp=UdpConfig(host=self.host))).connect()
        self._robot = self._context.__enter__()
        names = getattr(self._robot.info, "joint_names", None)
        if tuple(names or ()) != FIRMWARE_JOINTS:
            self._context.__exit__(None, None, None)
            self._context = None
            self._robot = None
            raise RuntimeError("connected robot joint names are not the Asimov 1 firmware order")
        return self

    def __exit__(self, exc_type, exc, traceback):
        if self._context is None:
            return False
        try:
            return self._context.__exit__(exc_type, exc, traceback)
        finally:
            self._context = None
            self._robot = None

    def read_state(self) -> RobotState:
        try:
            state = self._robot.get_state()
        except Exception as error:
            return RobotState(note=str(error))
        velocities = tuple(joint.vel for joint in state.joints)
        if any(value is None for value in velocities):
            velocity = None
        else:
            velocity = tuple(float(value) for value in velocities)
        return RobotState(
            joint_pos=tuple(float(value) for value in state.joint_pos),
            joint_vel=velocity,
            projected_gravity=None if state.gravity is None else tuple(float(value) for value in state.gravity),
            base_ang_vel_b=None if state.gyro is None else tuple(float(value) for value in state.gyro),
            joint_names=tuple(joint.name for joint in state.joints),
        )

    def publish(self, command: TrajectoryCommand) -> None:
        if command.mode != "move" or command.command_control != "trajectory":
            raise ValueError("Asimov trajectory packets are MOVE joint targets")
        if command.kp is not None or command.kd is not None:
            raise ValueError("this runtime does not override the firmware gain table")
        self._robot.trajectory(command.positions)
