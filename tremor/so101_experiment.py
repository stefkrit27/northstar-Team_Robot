"""Run LeRobot SO-101 teleoperation with raw, One Euro, or adaptive tremor filtering."""

import argparse
import csv
import math
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path

from remover import HOLD_SETTINGS, TremorRemover
from tremor_filter import MAX_STEPS, OneEuroFilter

MODES = ("raw", "filtered", "remover")
ARM = tuple(f"{name}.pos" for name in (
    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll",
))
GRIPPER = "gripper.pos"
JOINTS = (*ARM, GRIPPER)
# LeRobot expresses STS3215 arm angles in degrees using resolution minus one.
TICKS_PER_DEGREE = (MAX_STEPS - 1) / 360
DEFAULT_FPS = 60


def make_arm_filter(args):
    """Create one filter per arm joint, leaving the gripper command alone."""
    filters = {}
    scale = 1.0
    if args.mode == "filtered":
        filters = {
            joint: OneEuroFilter(args.min_cutoff, args.beta, args.d_cutoff)
            for joint in ARM
        }
    elif args.mode == "remover":
        scale = TICKS_PER_DEGREE
        for offset, joint in enumerate(ARM):
            smooth = TremorRemover(rate_hz=args.hz, **HOLD_SETTINGS)
            smooth.offset = offset
            filters[joint] = smooth

    def filter_action(action, timestamp):
        if not all(math.isfinite(action[joint]) for joint in JOINTS):
            raise ValueError("Non-finite SO-101 leader position")
        if not filters:
            return action
        filtered = action.copy()
        for joint, smooth in filters.items():
            filtered[joint] = smooth(action[joint] * scale, timestamp) / scale
        return filtered

    return filter_action


def calibrated_bounds(follower):
    """Convert LeRobot's calibrated encoder ranges to command bounds."""
    bounds = {GRIPPER: (0.0, 100.0)}
    for joint in ARM:
        motor = joint.removesuffix(".pos")
        calibration = follower.bus.calibration[motor]
        limit = (calibration.range_max - calibration.range_min) / (2 * TICKS_PER_DEGREE)
        if limit <= 0:
            raise ValueError(f"Invalid SO-101 follower calibration for {motor}")
        bounds[joint] = (-limit, limit)
    return bounds


def disconnect_if_connected(device):
    if device.is_connected:
        device.disconnect()


def run(args):
    from lerobot.processor import make_default_processors
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from lerobot.robots.utils import check_control_rate, make_robot_from_config
    from lerobot.scripts.lerobot_teleoperate import TeleoperateConfig, teleop_loop
    from lerobot.teleoperators.so_leader import SO101LeaderConfig
    from lerobot.teleoperators.utils import make_teleoperator_from_config
    from lerobot.utils.utils import init_logging

    cfg = TeleoperateConfig(
        teleop=SO101LeaderConfig(port=args.leader_port, id=args.leader_id, use_degrees=True),
        robot=SO101FollowerConfig(
            port=args.follower_port, id=args.follower_id, use_degrees=True,
            max_relative_target=args.max_relative_target,
        ),
        fps=args.hz,
        teleop_time_s=args.seconds,
    )
    filter_action = make_arm_filter(args)

    with args.csv.open("x", newline="") if args.csv else nullcontext() as output:
        writer = csv.writer(output) if output is not None else None
        if writer is not None:
            writer.writerow(["t_s", "mode"] + [
                f"{prefix}_{joint.removesuffix('.pos')}_{'pct' if joint == GRIPPER else 'deg'}"
                for prefix in ("raw", "filtered", "measured", "sent") for joint in JOINTS
            ])

        process_leader, process_robot, process_observation = make_default_processors()
        first_sample_at = None
        row = []
        bounds = {}

        def process_action(action_and_observation):
            nonlocal first_sample_at, row
            timestamp = time.monotonic()
            raw, observation = action_and_observation
            action = filter_action(process_leader(action_and_observation), timestamp)
            if writer is not None:
                if first_sample_at is None:
                    first_sample_at = timestamp
                row = [timestamp - first_sample_at, args.mode] + [
                    positions[joint] for positions in (raw, action, observation) for joint in JOINTS
                ]
            return action

        def process_bounded_action(action_and_observation):
            action = process_robot(action_and_observation)
            if not bounds:
                return action
            return {
                joint: min(upper, max(lower, action[joint]))
                for joint, (lower, upper) in bounds.items()
            }

        class LoggingFollower(SO101Follower):
            def send_action(self, action):
                sent = super().send_action(action)
                writer.writerow(row + [sent[joint] for joint in JOINTS])
                output.flush()
                return sent

        init_logging()
        leader = make_teleoperator_from_config(cfg.teleop)
        follower = LoggingFollower(cfg.robot) if writer is not None else make_robot_from_config(cfg.robot)
        check_control_rate(follower, cfg.fps, "--hz")

        try:
            with ExitStack() as devices:
                devices.callback(disconnect_if_connected, leader)
                leader.connect()
                devices.callback(disconnect_if_connected, follower)
                follower.connect()
                if args.mode == "remover":
                    bounds = calibrated_bounds(follower)
                teleop_loop(
                    teleop=leader,
                    robot=follower,
                    fps=cfg.fps,
                    duration=cfg.teleop_time_s,
                    teleop_action_processor=process_action,
                    robot_action_processor=process_bounded_action,
                    robot_observation_processor=process_observation,
                )
        except KeyboardInterrupt:
            pass


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="raw", help="filtered uses One Euro")
    parser.add_argument("--leader-port", required=True)
    parser.add_argument("--leader-id", required=True)
    parser.add_argument("--follower-port", required=True)
    parser.add_argument("--follower-id", required=True)
    parser.add_argument("--enable-motion", action="store_true", required=True)
    parser.add_argument("--csv", type=Path, help="Optional new CSV path")
    parser.add_argument("--hz", type=int, default=DEFAULT_FPS, help="Control rate (default: 60 Hz)")
    parser.add_argument("--seconds", type=float, help="Duration in seconds (default: until Ctrl+C)")
    parser.add_argument(
        "--max-relative-target", type=float,
        help="Optional limit on target distance in degrees or gripper percentage points",
    )
    parser.add_argument("--min-cutoff", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.01)
    parser.add_argument("--d-cutoff", type=float, default=1.0)
    args = parser.parse_args(argv)
    for name in ("hz", "seconds", "max_relative_target", "min_cutoff", "beta", "d_cutoff"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value < 0 or (value == 0 and name != "beta")):
            parser.error(f"Invalid --{name.replace('_', '-')}: {value}")
    if args.mode == "remover" and args.hz <= 16:
        parser.error("--mode remover requires --hz above 16 for its 4–8 Hz tremor band")
    if Path(args.leader_port).resolve() == Path(args.follower_port).resolve():
        parser.error("Use separate serial ports for the leader and follower")
    return args


if __name__ == "__main__":
    run(parse_args())
