"""Tests for the AI brain (features.py, tremor_brain.py). No arms needed.

Run from ~/hackathon-northstar/brain:
    uv run --python 3.12 --no-project python test_brain.py

The honest accuracy (sessions and a person it never saw) comes from train_brain.py.
These tests check behaviour: simple motions, the live plumbing, and safety.
"""

import csv
import math
import random
import time
from collections import Counter
from pathlib import Path

from features import NAMES, WINDOW, window_features
from tremor_brain import TremorBrain

RATE = 50.0
JOINTS = range(1, 8)
RECORDINGS = Path(__file__).resolve().parent.parent / "recordings"


def feed(brain, motion, seconds=6.0, start=0.0):
    """motion(joint, t) -> position. Returns every live guess after the first 2 s."""
    seen = []
    for k in range(int(round(seconds * RATE))):
        t = start + k / RATE
        brain.update({j: int(round(motion(j, t))) % 4096 or 1 for j in JOINTS}, t)
        if brain.state:
            seen.append(brain.state)
    return seen


def mostly(seen, state, share=0.9):
    c = Counter(seen)
    print(f"  {dict(c)}")
    return c[state] >= share * len(seen)


def test_features_shape_and_bad_input():
    f = window_features([[2000.0] * WINDOW for _ in JOINTS])
    assert len(f) == len(NAMES) == 8
    try:
        window_features([[2000.0] * (WINDOW - 1)])
    except ValueError:
        return
    raise AssertionError("accepted a short window")


def test_model_states():
    assert sorted(TremorBrain().states) == ["irregular", "moving", "shaking", "still"]


def test_still_with_sensor_noise_is_still():
    random.seed(1)
    seen = feed(TremorBrain(), lambda j, t: 2000 + random.choice([-1, 0, 0, 1]))
    assert mostly(seen, "still")


def test_shaking_is_shaking():
    seen = feed(TremorBrain(), lambda j, t: 2000 + (8 * math.sin(2 * math.pi * 5.5 * t + j) if 2 <= j <= 5 else 0))
    assert mostly(seen, "shaking")


def test_probabilities_for_live_window():
    brain = TremorBrain()
    assert brain.probs == {}
    feed(brain, lambda j, t: 2000 + (8 * math.sin(2 * math.pi * 5.5 * t + j) if 2 <= j <= 5 else 0))
    assert set(brain.probs) == set(brain.states) and abs(sum(brain.probs.values()) - 1) < 1e-6
    assert max(brain.probs, key=brain.probs.get) == brain.state
    brain.reset()
    assert brain.probs == {}


def test_slow_move_is_moving():
    seen = feed(TremorBrain(), lambda j, t: 2000 + 300 * math.sin(2 * math.pi * 0.25 * t + j))
    assert mostly(seen, "moving")


def test_real_recordings():
    """Sanity check on two of our recordings (they were in the training data)."""
    for name, state in [("hold_steady_sk2", "still"), ("hold_shake_sk2", "shaking")]:
        path = next(RECORDINGS.glob(f"*_{name}.csv"))
        rows = list(csv.DictReader(open(path)))
        brain, seen = TremorBrain(), []
        for r in rows:          # every Station row (~400/s): the brain keeps 50 Hz samples
            brain.update({j: int(float(r[f"m{j}"])) for j in JOINTS}, float(r["t"]))
            if brain.state:
                seen.append(brain.state)
        print(f"  {name}:", end="")
        assert mostly(seen, state, 0.8)


def test_says_learning_for_the_first_2_s():
    brain = TremorBrain()
    feed(brain, lambda j, t: 2000, seconds=1.9)
    assert brain.state is None and brain.label() == "learning..."
    feed(brain, lambda j, t: 2000, seconds=0.3, start=1.9)
    assert brain.state is not None


def test_repeated_and_unreported_frames_ignored():
    brain = TremorBrain()
    brain.update({j: 2000 for j in JOINTS}, 0.0)
    brain.update({j: 2100 for j in JOINTS}, 0.0)          # repeated time
    brain.update({j: 2100 for j in JOINTS}, -1.0)         # going back in time
    brain.update({1: 2100}, 0.02)                         # joints missing
    brain.update({**{j: 2100 for j in JOINTS}, 3: 0}, 0.04)  # joint not reported yet
    assert brain._count == 1 and list(brain._pos[1]) == [2000.0]


def test_wraparound_same_as_middle():
    def shake(base):
        return lambda j, t: base + 15 * math.sin(2 * math.pi * 5.5 * t + j)
    a, b = TremorBrain(), TremorBrain()
    feed(a, shake(2000))
    feed(b, shake(4090))      # crosses 4095 -> 0 all the time
    assert a.state == b.state == "shaking"
    assert abs(a.confidence - b.confidence) < 0.05


def test_jittery_ticks_keep_every_sample():
    brain = TremorBrain()
    for k in range(200):
        t = k / RATE + (0.004 if k % 2 else -0.004)   # +-4 ms timing jitter
        brain.update({j: 2000 + k for j in JOINTS}, max(t, 0.0))
    assert brain._count == 200, brain._count


def test_reset():
    brain = TremorBrain()
    feed(brain, lambda j, t: 2000, seconds=3)
    brain.reset()
    assert brain.state is None and brain._count == 0


def test_fast_enough_for_teleop():
    brain, worst, total, n = TremorBrain(), 0.0, 0.0, int(10 * RATE)
    for k in range(n):
        t = k / RATE
        s = time.perf_counter()
        brain.update({j: int(2000 + 15 * math.sin(2 * math.pi * 5.5 * t + j)) for j in JOINTS}, t)
        d = time.perf_counter() - s
        worst, total = max(worst, d), total + d
    print(f"  mean {1000 * total / n:.2f} ms, worst {1000 * worst:.1f} ms per tick (budget 20 ms)")
    assert total / n < 0.002


if __name__ == "__main__":
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {test.__name__} {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
