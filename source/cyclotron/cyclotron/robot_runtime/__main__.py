"""Entry point. Does not connect unless ``--host`` is passed.

    python -m cyclotron.robot_runtime --policy exported/policy.onnx --host 192.168.22.32

``--policy`` is an exported ``policy.onnx``. ``env.yaml`` has to sit in the same
folder. The operator command is UDP JSON ``{"vx", "vy", "yaw"}`` on
``--command-port`` (default 3131). That socket is not the robot's port.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Asimov 1 on-robot velocity runtime")
    parser.add_argument("--policy", type=Path, required=True, help="exported policy.onnx; env.yaml must sit beside it")
    parser.add_argument("--host", required=True, help="robot address for menlo-sdk UDP, for example 192.168.22.32")
    parser.add_argument("--command-host", default="0.0.0.0")
    parser.add_argument(
        "--command-port",
        type=int,
        default=3131,
        help="UDP JSON {vx, vy, yaw} from the operator. vx and vy are body-frame m/s, yaw is rad/s.",
    )
    parser.add_argument(
        "--command-timeout-s",
        type=float,
        default=0.5,
        help="after this long with no operator packet, vx, vy and yaw become 0",
    )
    args = parser.parse_args(argv)
    from cyclotron.robot_runtime.bundle import load_bundle
    from cyclotron.robot_runtime.observe import ACTION_DIM, OBS_DIM
    from cyclotron.robot_runtime.policy import Actor
    from cyclotron.robot_runtime.runtime import LocomotionLoop
    from cyclotron.robot_runtime.sdk_menlo import MenloRobotIO

    bundle = load_bundle(args.policy)
    actor = Actor(str(args.policy), OBS_DIM, ACTION_DIM)
    loop = LocomotionLoop(bundle, actor, command_timeout_s=args.command_timeout_s)
    ankle = "parallel-ankle" if bundle.parallel_ankle else "joint-pd"
    print(
        f"policy {bundle.path} rate {1.0 / bundle.policy_period_s:.0f} Hz actuators {ankle}",
        flush=True,
    )
    try:
        with MenloRobotIO(args.host) as io:
            loop.run(io, command_host=args.command_host, command_port=args.command_port)
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
