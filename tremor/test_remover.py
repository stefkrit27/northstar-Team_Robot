"""Tests for the tremor remover (remover.py). No arms needed.

Run from ~/hackathon-northstar/tremor:
    uv run --python 3.12 --no-project python test_remover.py
"""

import math

from remover import HOLD_SETTINGS, JointRemovers, TremorRemover

RATE = 50.0  # Hz, what teleop sees per joint


def times(seconds: float) -> list[float]:
    return [k / RATE for k in range(int(seconds * RATE))]


def rms(xs: list[float]) -> float:
    return math.sqrt(sum(x * x for x in xs) / len(xs))


def min_jerk(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def run(remover, ts, xs):
    return [remover(x, t) for t, x in zip(ts, xs)]


def removed(out, base, trem, start_s):
    k = int(start_s * RATE)
    return 1 - rms([o - b for o, b in zip(out[k:], base[k:])]) / rms(trem[k:])


def test_removes_steady_tremor_while_holding():
    ts = times(10)
    trem = [15 * math.sin(2 * math.pi * 5.5 * t + 0.3) for t in ts]
    out = run(TremorRemover(), ts, [2000 + d for d in trem])
    r = removed(out, [2000] * len(ts), trem, 4)
    print(f"  5.5 Hz hold: {100 * r:.0f}% removed")
    assert r > 0.8


def test_follows_slow_frequency_drift():
    ts = times(12)
    phase, trem = 0.0, []
    for t in ts:
        phase += 2 * math.pi * (5 + t / 12) / RATE       # 5 Hz -> 6 Hz
        trem.append(15 * math.sin(phase))
    out = run(TremorRemover(), ts, [2000 + d for d in trem])
    r = removed(out, [2000] * len(ts), trem, 8)
    print(f"  5 -> 6 Hz drift: {100 * r:.0f}% removed")
    assert r > 0.7


def test_strong_and_weak_shakes_alike():
    ts = times(12)
    trem = [(8 if t < 6 else 40) * math.sin(2 * math.pi * 5 * t) for t in ts]
    out = run(TremorRemover(), ts, [2000 + d for d in trem])
    weak = removed(out[:300], [2000] * 300, trem[:300], 3)
    strong = removed(out, [2000] * len(ts), trem, 7)
    print(f"  weak shake: {100 * weak:.0f}% removed, strong shake: {100 * strong:.0f}% removed")
    assert weak > 0.6 and strong > 0.8


def test_reports_tremor_frequency():
    ts = times(6)
    rem = TremorRemover()
    run(rem, ts, [2000 + 15 * math.sin(2 * math.pi * 5.5 * t) for t in ts])
    print(f"  estimated {rem.frequency:.2f} Hz, size {rem.amplitude:.1f} (true 5.50 Hz, {15 / math.sqrt(2):.1f})")
    assert abs(rem.frequency - 5.5) < 0.2
    assert abs(rem.amplitude - 15 / math.sqrt(2)) < 2


def irregular_tremor(ts):
    """A more hand-like shake: size and frequency wander."""
    phase, out = 0.0, []
    for t in ts:
        phase += 2 * math.pi * (5.5 + 0.4 * math.sin(2 * math.pi * 0.3 * t)) / RATE
        out.append((12 + 6 * math.sin(2 * math.pi * 0.7 * t)) * math.sin(phase))
    return out


def test_hold_smoothing_removes_more_while_holding():
    ts = times(12)
    trem = irregular_tremor(ts)
    xs = [2000 + d for d in trem]
    plain = removed(run(TremorRemover(), ts, xs), [2000] * len(ts), trem, 5)
    hold = removed(run(TremorRemover(**HOLD_SETTINGS), ts, xs), [2000] * len(ts), trem, 5)
    print(f"  irregular shake, holding: {100 * plain:.0f}% removed, with hold smoothing {100 * hold:.0f}%")
    assert hold > plain + 0.05 and hold > 0.9


def test_hold_smoothing_does_not_lag_reaches():
    ts = times(12)
    trem = irregular_tremor(ts)
    base = [1500 + 300 * min_jerk((t - 6) / 0.6) for t in ts]   # shaky fast reach
    xs = [b + d for b, d in zip(base, trem)]
    reach = range(int(5.8 * RATE), int(7.2 * RATE))

    def worst(remover):
        out = run(remover, ts, xs)
        return max(abs(out[i] - base[i]) for i in reach)

    plain, hold = worst(TremorRemover()), worst(TremorRemover(**HOLD_SETTINGS))
    print(f"  shaky fast reach, worst error: {plain:.1f} steps, with hold smoothing {hold:.1f}")
    assert hold < plain + 8


def test_slow_reach_passes_unchanged():
    ts = times(8)
    xs = [1500 + 400 * min_jerk((t - 2) / 2) for t in ts]   # hold, 2 s reach, hold
    out = run(TremorRemover(), ts, xs)
    worst = max(abs(o - x) for o, x in zip(out, xs))
    print(f"  slow reach, no tremor: max change {worst:.1f} steps")
    assert worst < 3


def test_fast_reach_passes_unchanged():
    ts = times(8)
    xs = [1500 + 300 * min_jerk((t - 3) / 0.4) for t in ts]  # 300 steps in 0.4 s
    out = run(TremorRemover(), ts, xs)
    worst = max(abs(o - x) for o, x in zip(out, xs))
    print(f"  fast reach, no tremor: max change {worst:.1f} steps")
    assert worst < 5


def test_off_when_no_tremor():
    ts = times(6)
    rem = TremorRemover()
    run(rem, ts, [2000 + 0.5 * math.sin(2 * math.pi * 5 * t) for t in ts])
    assert rem.strength < 0.1


def test_gain_zero_is_raw():
    ts = times(6)
    xs = [2000 + 15 * math.sin(2 * math.pi * 5 * t) for t in ts]
    assert run(TremorRemover(gain=0.0), ts, xs) == xs


def test_repeated_timestamp_keeps_last_output():
    rem = TremorRemover()
    rem(2000, 0.0)
    out = rem(2010, 0.02)
    assert rem(2500, 0.02) == out
    assert rem(2500, 0.01) == out


def test_joint_removers_handle_wraparound():
    jr = JointRemovers()
    outs = []
    for t in times(6):
        pos = int(round(4090 + 20 * t + 15 * math.sin(2 * math.pi * 5 * t))) % 4096
        outs.append(jr.filter(3, pos, t))
    assert all(0 <= o < 4096 for o in outs)
    jumps = [min(abs(b - a), 4096 - abs(b - a)) for a, b in zip(outs, outs[1:])]
    assert max(jumps) < 30, max(jumps)


def test_set_gain_and_status():
    jr = JointRemovers()
    jr.filter(1, 2000, 0.0)
    jr.set_gain(0.3)
    jr.filter(2, 2000, 0.0)
    assert all(f.gain == 0.3 for f in jr._filters.values())
    assert jr.status(9) == (None, 0.0, 0.0)
    assert jr.status(1)[0] is None


def test_bad_params():
    for kwargs in [dict(f_low=8, f_high=4), dict(f_high=30), dict(q=0), dict(gain=1.5), dict(min_tremor=0),
                   dict(hold_cutoff=0), dict(hold_lag=-1)]:
        try:
            TremorRemover(**kwargs)
        except ValueError:
            continue
        raise AssertionError(f"accepted {kwargs}")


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
