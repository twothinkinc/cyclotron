# Running a policy on Asimov 1

`./cyclotron.sh --robot` runs an exported stock velocity policy on the robot.
It loads `policy.onnx`, builds the observation the policy was trained with, and
streams position targets in the robot's actuator order through
[menlo-sdk](https://docs.asimov.inc/sdk). The ONNX metadata is checked against
this runtime's own copy of the stock task and refused on any mismatch. See
[Export](export.md) for what that handshake contains.

This is the stock Asimov 1 velocity task only: 23 policy joints, the observation
terms in `velocity_env_cfg.py`, and either the joint-space PD actuators or the
parallel-ankle actuator model. A task with a different observation, joint order,
scale, or gain is refused rather than driven.

## Quick start

Export a checkpoint first (`./cyclotron.sh --export`). Then, with `menlo-sdk`
installed and the robot's UDP control enabled:

```bash
./cyclotron.sh --robot \
    --policy logs/rsl_rl/<experiment_name>/<run>/exported/policy.onnx \
    --host 192.168.22.32
```

`env.yaml` has to sit next to `policy.onnx`, which is where `--export` writes
it. `--host` is the robot address the SDK's `UdpConfig` uses.

The process connects, then at 50 Hz reads the robot and publishes one
trajectory setpoint. Asimov Edge turns the firmware walking policy off while a
trajectory is in force: this process is the balance loop. Edge also damps the
robot two seconds after the last setpoint, so a stalled process does not leave
the actuators holding a pose.

Put the robot in an armed STAND or in MOVE before starting, the way
[joint control](https://docs.asimov.inc/sdk/joints) describes. A trajectory is
refused in DAMP. For a first run, support the robot and keep Asimov Manager
open at the E-stop.

## Operator command

The runtime listens on UDP port 3131 (override with `--command-port`) for one
JSON object:

```json
{"vx": 0.3, "vy": 0.0, "yaw": 0.0}
```

`vx` and `vy` are body-frame m/s and `yaw` is body-frame rad/s, the same
command the training environment observes, with no extra scale. Values outside
the stock task's sampled ranges are clamped to those ranges: forward and back
-0.6 to 0.8 m/s, sideways -0.5 to 0.5 m/s, yaw -0.8 to 0.8 rad/s.

If no packet arrives, or the last one is older than `--command-timeout-s`
(half a second by default), the command is `(0, 0, 0)`. The policy keeps
running and is asked to balance in place. That timeout does not damp the robot.

`{"estop": true}` latches the loop: it stops evaluating the policy and keeps
publishing the last joint target. The physical stop is the E-stop in Asimov
Manager. Clearing the latch takes a new process.

## What gets sent

Actions are position targets in the trained joint order:
`target = action * scale + standing pose`, then the ankle-roll clip. Those
targets are packed into the 25-actuator firmware order. Ankles are converted
from pitch and roll to motors A and B, which is the frame `Robot.trajectory`
takes, and clamped to the firmware limits (pitch ±0.35 rad, roll ±0.1 rad).
Neck yaw and neck pitch are held at the position measured on the first good
sample. `kp` and `kd` are left unset so the firmware gain table is used; the
export's gains still have to match the actuator model the run trained with.

The two IMU observations, base angular velocity and projected gravity, are the
body-frame values the robot reports. The training delay on those terms is
evaluated at lag 0, which is inside the trained range. Joint positions are
relative to the standing pose. Joint velocities use the trained scale of 0.1.
