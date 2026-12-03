"""Replay a leader recording through the real teleop logic with a simulated follower.

Estimates how steady the follower itself would be, including teleop's deadband,
before we have the arms. The follower is modelled as reaching each commanded goal
instantly (no motor smoothing), so real arms should look at least this steady.

Run from ~/hackathon-northstar/teleop:
    uv run --python 3.12 --no-project --with numpy --with scipy python replay.py --who sk2 sk3
"""

import argparse
import glob
from pathlib import Path

from tremor_teleop import MODES, TremorTeleop
from config import MotorConfig
from mirror import MotorState

FULL_RANGE = dict(range_min=0, range_max=4095)


def replay(ts, joints: dict[int, list[int]], mode: str, deadband: int) -> dict[int, list[int]]:
    """Follower position per tick for each joint, given leader positions per tick."""
    teleop = TremorTeleop(mode, MotorConfig(deadband=deadband, current_threshold=0), brain=False)
    follower = {}
    path = {m: [] for m in joints}
    for k, t in enumerate(ts):
        leader = {m: MotorState(present_position=int(xs[k]), target_position=int(xs[k]), **FULL_RANGE)
                  for m, xs in joints.items()}
        if not follower:   # follower starts where the leader maps to
            first = {m: teleop.filtered_position(m, s.present_position, t) for m, s in leader.items()}
            follower = {m: MotorState(present_position=p, target_position=p, **FULL_RANGE) for m, p in first.items()}
        for cmd in teleop.tick(leader, follower, t):
            if cmd.goal is not None:
                follower[cmd.motor_id].present_position = cmd.goal
                follower[cmd.motor_id].target_position = cmd.goal
        for m in joints:
            path[m].append(follower[m].present_position)
    return path


def main():
    import numpy as np

    sys_path = Path(__file__).resolve().parent.parent / "tremor"
    import sys
    sys.path.insert(0, str(sys_path))
    import evaluate_remover as ev

    p = argparse.ArgumentParser()
    p.add_argument("--who", nargs="*", default=["sk2", "sk3"])
    p.add_argument("--labels", nargs="*", default=["hold_shake", "move_shake", "move_steady"])
    p.add_argument("--deadbands", nargs="*", type=int, default=[20, 8])
    a = p.parse_args()

    print("Shake (4-8 Hz) that reaches the simulated follower, % of the leader's shake")
    print(f"  {'label':12} {'deadband':>8} " + " ".join(f"{m:>9}" for m in MODES.values()))
    for label in a.labels:
        files = [f for w in a.who for f in glob.glob(str(ev.RECORDINGS / f"*_{label}_{w}.csv"))]
        for db in a.deadbands:
            res = {m: [] for m in MODES.values()}
            for f in files:
                ts, joints = ev.load_recording(f)
                joints = {m: [int(v) for v in xs] for m, xs in joints.items()}
                lead = sum(ev.band_rms(ev.unwrap(np.array(xs)), 4, 8) ** 2 for xs in joints.values())
                for mode in MODES.values():
                    path = replay(list(ts), joints, mode, db)
                    fol = sum(ev.band_rms(ev.unwrap(np.array(xs)), 4, 8) ** 2 for xs in path.values())
                    res[mode].append(100 * (fol / lead) ** 0.5 if lead else float("nan"))
            print(f"  {label:12} {db:8} " + " ".join(f"{np.mean(v):8.0f}%" for v in res.values()))


if __name__ == "__main__":
    main()
