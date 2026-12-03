"""Tests for synth_tremor.py: does the fake tremor behave like the real thing?

Run from ~/hackathon-northstar/tremor:
    uv run --python 3.12 --no-project python test_synth_tremor.py
"""

import math
import os
import random
import tempfile

from synth_tremor import (
    MAX_STEPS, Person, add_tremor, clean_motion_plan, clean_position,
    generate_session, read_csv, sample_times, write_csv,
)


def dominant_freq(ts: list[float], xs: list[float], lo: float = 2.0, hi: float = 10.0) -> float:
    """Strongest frequency in xs, scanning lo..hi Hz (works on uneven timestamps)."""
    best_f, best_p = lo, -1.0
    f = lo
    while f <= hi:
        re = sum(x * math.cos(2 * math.pi * f * t) for t, x in zip(ts, xs))
        im = sum(x * math.sin(2 * math.pi * f * t) for t, x in zip(ts, xs))
        if re * re + im * im > best_p:
            best_f, best_p = f, re * re + im * im
        f += 0.05
    return best_f


def mean_abs(xs: list[float]) -> float:
    return sum(abs(x) for x in xs) / len(xs)


def hold_time(tr) -> list[float]:
    """Seconds since intended motion last stopped, per sample."""
    out, still = [], 0.0
    for k, t in enumerate(tr.t):
        dt = t - tr.t[k - 1] if k else 0.0
        still = 0.0 if tr.moving[k] else still + dt
        out.append(still)
    return out


def test_same_seed_same_data():
    _, a = generate_session(30, joints=2, seed=5)
    _, b = generate_session(30, joints=2, seed=5)
    _, c = generate_session(30, joints=2, seed=6)
    assert a[1].shaky == b[1].shaky
    assert a[1].shaky != c[1].shaky


def test_timing_like_leader_stream():
    ts = sample_times(60, random.Random(1))
    gaps = [b - a for a, b in zip(ts, ts[1:])]
    mean = sum(gaps) / len(gaps)
    print(f"timing: mean dt {mean * 1000:.1f} ms, max gap {max(gaps) * 1000:.0f} ms")
    assert all(g > 0 for g in gaps)
    assert 0.045 < mean < 0.06
    assert max(gaps) > 0.08  # some frames dropped


def test_positions_are_valid_encoder_values():
    _, traces = generate_session(60, joints=8, seed=2, dyskinesia=True)
    for tr in traces.values():
        assert all(isinstance(p, int) and 0 <= p < MAX_STEPS for p in tr.shaky)


def test_clean_motion_is_smooth():
    rng = random.Random(3)
    ts = sample_times(60, rng)
    plan = clean_motion_plan(60, rng)
    clean = [clean_position(plan, t) for t in ts]
    jumps = [abs(b - a) for a, b in zip(clean, clean[1:])]
    print(f"clean motion: max change per sample {max(jumps):.0f} steps")
    assert max(jumps) < 150


def test_tremor_frequency_in_person_band():
    for seed in range(4):
        person, traces = generate_session(60, joints=1, seed=seed)
        tr = traces[1]
        f = dominant_freq(tr.t, tr.tremor)
        print(f"  seed {seed}: person {person.base_freq:.2f} Hz, measured {f:.2f} Hz")
        assert abs(f - person.base_freq) <= person.freq_drift + 0.3


def test_tremor_suppressed_while_moving():
    _, traces = generate_session(300, joints=4, seed=11)
    moving, settled = [], []
    for tr in traces.values():
        held = hold_time(tr)
        for k, x in enumerate(tr.tremor):
            if tr.moving[k]:
                moving.append(x)
            elif held[k] > 3.0:
                settled.append(x)
    ratio = mean_abs(moving) / mean_abs(settled)
    print(f"tremor while moving / while holding: {ratio:.2f}")
    assert ratio < 0.5


def test_tremor_reemerges_during_hold():
    rng = random.Random(4)
    person = Person(base_freq=5.0, freq_drift=0.0, amp=50.0, reemerge_s=2.0,
                    dyskinesia=0.0, burst_on=(1e9, 1e9), burst_off=(1.0, 1.0))
    ts = sample_times(12, rng, jitter=0.0, drop_prob=0.0)
    # Reach for 2 s, then hold for 10 s.
    clean = [2048 + 800 * min(1.0, t / 2.0) for t in ts]
    tr = add_tremor(ts, clean, person, rng, noise_std=0.0)
    early = [x for t, x in zip(ts, tr.tremor) if 2.1 <= t < 2.6]
    late = [x for t, x in zip(ts, tr.tremor) if 6.0 <= t < 8.0]
    print(f"hold: tremor {mean_abs(early):.1f} just after stopping -> {mean_abs(late):.1f} later")
    assert mean_abs(early) < 0.6 * mean_abs(late)


def test_bursts_make_amplitude_vary():
    _, traces = generate_session(120, joints=1, seed=8)
    tr = traces[1]
    held = hold_time(tr)
    window_amps = []
    for start in range(0, 120, 2):
        xs = [x for t, x, h in zip(tr.t, tr.tremor, held) if start <= t < start + 2 and h > 3]
        if len(xs) > 10:
            window_amps.append(mean_abs(xs))
    print(f"2 s windows while holding: amplitude {min(window_amps):.1f} .. {max(window_amps):.1f}")
    assert max(window_amps) > 2.5 * min(window_amps)


def slow_drift(xs: list[float], n: int = 20) -> float:
    """Largest 1-second average: tremor averages out, slow drift does not."""
    return max(abs(sum(xs[i:i + n]) / n) for i in range(len(xs) - n))


def test_dyskinesia_adds_slow_drift():
    _, plain = generate_session(60, joints=1, seed=9)
    person, dysk = generate_session(60, joints=1, seed=9, dyskinesia=True)
    assert person.dyskinesia > 0
    plain_drift, dysk_drift = slow_drift(plain[1].tremor), slow_drift(dysk[1].tremor)
    print(f"slow drift: {plain_drift:.1f} without dyskinesia, {dysk_drift:.1f} with "
          f"(limit {person.dyskinesia:.0f} x joint scale)")
    assert plain_drift < 5
    assert dysk_drift > 20
    assert dysk_drift <= person.dyskinesia * 1.2 + 1


def test_csv_round_trip():
    _, traces = generate_session(10, joints=3, seed=1)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "s.csv")
        write_csv(path, traces)
        back = read_csv(path)
    assert sorted(back) == [1, 2, 3]
    assert back[2].shaky == traces[2].shaky
    assert abs(back[2].clean[5] - traces[2].clean[5]) < 0.01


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
