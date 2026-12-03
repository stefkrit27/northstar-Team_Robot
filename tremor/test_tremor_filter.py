"""Tests for tremor_filter.py on synthetic leader data (no arms needed).

Run from ~/hackathon-northstar/tremor:
    uv run --python 3.12 --no-project python test_tremor_filter.py

Leader data arrives at about 20 Hz, so every test samples at 20 Hz.
"""

import math
import random

from tremor_filter import MAX_STEPS, JointFilters, OneEuroFilter

RATE_HZ = 20.0
DT = 1.0 / RATE_HZ


def times(seconds: float) -> list[float]:
    return [i * DT for i in range(int(seconds * RATE_HZ))]


def tremor(t: float, freq_hz: float = 5.0, amp: float = 40.0) -> float:
    return amp * math.sin(2 * math.pi * freq_hz * t + 0.3)


def rms(values: list[float]) -> float:
    return math.sqrt(sum(v * v for v in values) / len(values))


def run(signal: list[float], ts: list[float], f: OneEuroFilter) -> list[float]:
    return [f(x, t) for x, t in zip(signal, ts)]


def lag_samples(clean: list[float], out: list[float], max_shift: int = 20) -> int:
    """Shift (in samples) that best aligns out to clean."""
    best_k, best_err = 0, float("inf")
    for k in range(max_shift + 1):
        err = rms([o - c for o, c in zip(out[k:], clean[: len(clean) - k])])
        if err < best_err:
            best_k, best_err = k, err
    return best_k


def test_holding_still_removes_tremor():
    ts = times(10)
    clean = [2048.0] * len(ts)
    shaky = [c + tremor(t) for c, t in zip(clean, ts)]
    out = run(shaky, ts, OneEuroFilter())
    settle = int(RATE_HZ)  # ignore first second
    raw_err = rms([s - c for s, c in zip(shaky[settle:], clean[settle:])])
    out_err = rms([o - c for o, c in zip(out[settle:], clean[settle:])])
    print(f"hold still, 5 Hz ±40: tremor RMS {raw_err:.1f} -> {out_err:.1f} steps "
          f"({100 * (1 - out_err / raw_err):.0f}% removed)")
    assert out_err < 0.3 * raw_err


def test_tremor_removed_across_frequencies():
    for freq in (4.0, 5.0, 6.0, 7.0):
        ts = times(10)
        shaky = [2048.0 + tremor(t, freq_hz=freq) for t in ts]
        out = run(shaky, ts, OneEuroFilter())
        settle = int(RATE_HZ)
        raw_err = rms([s - 2048.0 for s in shaky[settle:]])
        out_err = rms([o - 2048.0 for o in out[settle:]])
        print(f"  {freq:.0f} Hz: {100 * (1 - out_err / raw_err):.0f}% removed")
        assert out_err < 0.3 * raw_err


def test_intended_reach_has_small_lag():
    ts = times(10)
    clean = [2048.0 + 600.0 * math.sin(2 * math.pi * 0.3 * t) for t in ts]
    out = run(clean, ts, OneEuroFilter())
    k = lag_samples(clean, out)
    print(f"slow reach, no tremor: lag {k} samples = {k * DT * 1000:.0f} ms")
    assert k * DT <= 0.25


def test_reach_with_tremor_beats_raw():
    random.seed(1)
    ts = times(20)
    clean = [2048.0 + 600.0 * math.sin(2 * math.pi * 0.2 * t) for t in ts]
    shaky = [c + tremor(t) + random.gauss(0, 3) for c, t in zip(clean, ts)]
    out = run(shaky, ts, OneEuroFilter())
    k = lag_samples(clean, out)
    raw_err = rms([s - c for s, c in zip(shaky, clean)])
    # Compare after removing lag, so we measure leftover tremor, not delay.
    out_err = rms([o - c for o, c in zip(out[k:], clean[: len(clean) - k])])
    print(f"reach + tremor: error {raw_err:.1f} -> {out_err:.1f} steps, lag {k * DT * 1000:.0f} ms")
    assert out_err < 0.5 * raw_err


def test_encoder_wrap_has_no_jump():
    ts = times(4)
    # Ramp from 3900 up through 4095 -> 0 -> ~300.
    raw = [int(3900 + 100 * t) % MAX_STEPS for t in ts]
    jf = JointFilters()
    out = [jf.filter(1, p, t) for p, t in zip(raw, ts)]
    max_jump = max(
        min(abs(b - a), MAX_STEPS - abs(b - a)) for a, b in zip(out, out[1:])
    )
    print(f"wrap 4095->0: max step between outputs {max_jump}")
    assert max_jump < 20
    assert all(0 <= p < MAX_STEPS for p in out)


def test_motors_are_independent():
    jf = JointFilters()
    for t in times(2):
        a = jf.filter(1, 1000, t)
        b = jf.filter(2, 3000, t)
    assert (a, b) == (1000, 3000)


def test_repeated_timestamp_keeps_output():
    f = OneEuroFilter()
    f(100.0, 0.0)
    y1 = f(200.0, 0.05)
    y2 = f(999.0, 0.05)
    assert y1 == y2


def test_constant_input_is_unchanged():
    jf = JointFilters()
    out = [jf.filter(3, 2222, t) for t in times(3)]
    assert set(out) == {2222}


def test_bad_params_rejected():
    for kwargs in ({"min_cutoff": 0}, {"d_cutoff": -1}, {"beta": -0.1}):
        try:
            OneEuroFilter(**kwargs)
        except ValueError:
            continue
        raise AssertionError(f"accepted {kwargs}")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {test.__name__} {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
