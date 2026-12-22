"""On-robot runner for an exported Asimov 1 velocity policy.

Importing this package loads the observation math and the policy handshake. It
does not import menlo-sdk and it does not open a socket. Connect with
``robot_runtime.sdk_menlo.MenloRobotIO`` only when a process is ready to stream
joint targets.
"""

from .bundle import load_bundle
from .runtime import LocomotionLoop

__all__ = ["LocomotionLoop", "load_bundle"]
