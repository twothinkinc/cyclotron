"""Operator velocity for the policy. This is not the robot's UDP port.

The robot is driven with joint targets. This socket is how an operator asks the
policy to walk: one JSON object ``{"vx", "vy", "yaw"}``. ``vx`` and ``vy`` are
body-frame m/s and ``yaw`` is body-frame rad/s, the same units as the training
command, with no stick scale. A packet older than the timeout, or no packet yet,
is ``(0, 0, 0)`` so the policy balances in place. Values are clamped to the
ranges the stock task samples.
"""

from __future__ import annotations

import json
import math
import socket

from .bundle import clamp_command


def _finite_triple(packet):
    try:
        values = tuple(float(packet[key]) for key in ("vx", "vy", "yaw"))
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in values):
        return None
    return values


class VelocityCommand:
    def __init__(self, timeout_s: float):
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("command timeout must be a positive number of seconds")
        self.timeout_s = float(timeout_s)
        self.vx = self.vy = self.yaw = 0.0
        self._stamp = None
        self.estop_request = False

    def update_packet(self, packet, now: float) -> None:
        if not isinstance(packet, dict):
            return
        if packet.get("estop") is True:
            self.estop_request = True
        velocity = _finite_triple(packet)
        if velocity is None:
            return
        self.vx, self.vy, self.yaw = velocity
        self._stamp = float(now)

    def clear_request(self) -> None:
        self.estop_request = False

    def fresh(self, now: float) -> bool:
        return self._stamp is not None and float(now) - self._stamp <= self.timeout_s

    def velocity(self, now: float) -> tuple[float, float, float]:
        if not self.fresh(now):
            return (0.0, 0.0, 0.0)
        return clamp_command(self.vx, self.vy, self.yaw)


class UdpJson:
    """Non-blocking datagram socket. Malformed payloads are skipped."""

    def __init__(self, host: str, port: int):
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._socket.bind((host, port))
        self._socket.setblocking(False)
        self.port = self._socket.getsockname()[1]

    def poll(self) -> list[dict]:
        packets = []
        while True:
            try:
                data, _ = self._socket.recvfrom(4096)
            except BlockingIOError:
                return packets
            try:
                packet = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(packet, dict):
                packets.append(packet)

    def close(self) -> None:
        self._socket.close()
