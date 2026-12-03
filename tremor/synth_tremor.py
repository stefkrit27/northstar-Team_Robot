"""Step 6: realistic synthetic tremor for training and testing filters.

Makes pairs of (clean intended motion, shaky leader reading) per joint, in
ST3215 encoder steps, sampled like the real leader stream (~20 Hz with timing
jitter and dropped frames).

Clean motion: until real leader logs exist (Step 5), clean motion is generated
here as holds, minimum-jerk reaches and slow drawing strokes. Once logs exist,
`add_tremor` can be applied to real clean recordings instead.

Tremor model (Parkinson's-like, not a fixed sine):
  - frequency 4-7 Hz per person, drifting slowly by up to +-1 Hz
  - amplitude per person and joint, with slow modulation and on/off bursts
  - suppressed during movement, re-emerging a few seconds into a hold
  - optional dyskinesia: irregular, slower, larger involuntary drift
  - sensor noise and integer quantisation

Usage:
    uv run --python 3.12 --no-project python synth_tremor.py            # summary + One Euro check
    uv run --python 3.12 --no-project python synth_tremor.py --csv out.csv --seconds 300 --seed 7
"""

import argparse
import csv
import math
import random
from dataclasses import dataclass, field

MAX_STEPS = 4096
NOMINAL_RATE_HZ = 20.0
POS_MIN, POS_MAX = 400, 3700  # keep synthetic joints well inside the encoder range


# ---------------------------------------------------------------- timing

def sample_times(seconds: float, rng: random.Random, rate_hz: float = NOMINAL_RATE_HZ,
                 jitter: float = 0.15, drop_prob: float = 0.03) -> list[float]:
    """Timestamps like the leader stream: ~rate_hz, jittered, some frames dropped."""
    dt = 1.0 / rate_hz
    ts, t = [], 0.0
    while t < seconds:
        if rng.random() >= drop_prob:
            ts.append(t)
        t += dt * (1.0 + rng.uniform(-jitter, jitter))
    return ts


# ---------------------------------------------------------- clean motion

def _min_jerk(s: float) -> float:
    """Minimum-jerk position profile for s in [0, 1] (smooth human reach)."""
    return 10 * s**3 - 15 * s**4 + 6 * s**5


@dataclass
class _Segment:
    kind: str          # "hold", "reach" or "draw"
    start: float
    end: float
    p0: float
    p1: float = 0.0
    freq: float = 0.0
    amp: float = 0.0
    phase: float = 0.0


def clean_motion_plan(seconds: float, rng: random.Random, start: float = 2048.0) -> list[_Segment]:
    """Random sequence of holds, reaches and drawing strokes for one joint."""
    segs, t, p = [], 0.0, start
    while t < seconds:
        kind = rng.choices(["hold", "reach", "draw"], weights=[0.4, 0.4, 0.2])[0]
        if kind == "hold":
            d = rng.uniform(1.5, 5.0)
            segs.append(_Segment("hold", t, t + d, p))
        elif kind == "reach":
            d = rng.uniform(0.6, 2.0)
            target = min(POS_MAX, max(POS_MIN, p + rng.choice([-1, 1]) * rng.uniform(250, 900)))
            segs.append(_Segment("reach", t, t + d, p, target))
            p = target
        else:
            d = rng.uniform(2.0, 5.0)
            f = rng.uniform(0.3, 1.0)
            # Whole cycles so the stroke ends where it started.
            d = max(1, round(d * f)) / f
            segs.append(_Segment("draw", t, t + d, p, freq=f, amp=rng.uniform(40, 180),
                                 phase=0.0))
        t += d
    return segs


def clean_position(segs: list[_Segment], t: float) -> float:
    for s in segs:
        if s.start <= t < s.end or s is segs[-1]:
            if s.kind == "hold":
                return s.p0
            u = min(1.0, max(0.0, (t - s.start) / (s.end - s.start)))
            if s.kind == "reach":
                return s.p0 + (s.p1 - s.p0) * _min_jerk(u)
            return s.p0 + s.amp * math.sin(2 * math.pi * s.freq * (t - s.start))
    return segs[-1].p0


# ---------------------------------------------------------------- tremor

@dataclass
class Person:
    """Tremor characteristics of one simulated person."""
    base_freq: float          # Hz
    freq_drift: float         # max drift from base, Hz
    amp: float                # typical tremor amplitude, encoder steps
    reemerge_s: float         # seconds into a hold before tremor returns fully
    dyskinesia: float         # amplitude of irregular drift, steps (0 = none)
    burst_on: tuple[float, float] = (2.0, 8.0)
    burst_off: tuple[float, float] = (0.5, 3.0)

    @staticmethod
    def random(rng: random.Random, dyskinesia: bool = False) -> "Person":
        return Person(
            base_freq=rng.uniform(4.0, 7.0),
            freq_drift=rng.uniform(0.3, 1.0),
            amp=rng.uniform(15.0, 80.0),
            reemerge_s=rng.uniform(1.0, 3.0),
            dyskinesia=rng.uniform(60.0, 200.0) if dyskinesia else 0.0,
        )


@dataclass
class TremorTrace:
    t: list[float]
    clean: list[float]
    shaky: list[int]
    tremor: list[float] = field(default_factory=list)   # tremor part only, for analysis
    moving: list[bool] = field(default_factory=list)    # intended motion active


MOVE_SPEED = 120.0   # steps/s above which the hand counts as moving
SUPPRESSED = 0.2     # tremor scale while moving


def add_tremor(ts: list[float], clean: list[float], person: Person, rng: random.Random,
               joint_scale: float = 1.0, noise_std: float = 2.0) -> TremorTrace:
    """Add Parkinson's-like tremor to a clean joint trajectory sampled at ts."""
    out = TremorTrace(t=list(ts), clean=list(clean), shaky=[])
    phase, drift = rng.uniform(0, 2 * math.pi), 0.0
    burst_on, burst_left = True, rng.uniform(*person.burst_on)
    burst_level, still_for = 1.0, person.reemerge_s  # start as if already holding
    dysk, dysk_v = 0.0, 0.0
    mod_period, mod_phase = rng.uniform(6.0, 15.0), rng.uniform(0, 2 * math.pi)

    for i, t in enumerate(ts):
        dt = ts[i] - ts[i - 1] if i else 1.0 / NOMINAL_RATE_HZ

        # Intended speed decides suppression and re-emergence.
        if i:
            speed = abs(clean[i] - clean[i - 1]) / dt
        else:
            speed = 0.0
        moving = speed > MOVE_SPEED
        still_for = 0.0 if moving else still_for + dt
        if moving:
            motion_scale = SUPPRESSED
        else:
            motion_scale = SUPPRESSED + (1 - SUPPRESSED) * min(1.0, still_for / person.reemerge_s)

        # Bursts: on/off state with smooth ramps.
        burst_left -= dt
        if burst_left <= 0:
            burst_on = not burst_on
            burst_left = rng.uniform(*(person.burst_on if burst_on else person.burst_off))
        target = 1.0 if burst_on else 0.1
        burst_level += (target - burst_level) * min(1.0, dt / 0.3)

        # Slow amplitude modulation (fatigue, stress, medication wearing off).
        slow = 0.7 + 0.3 * math.sin(2 * math.pi * t / mod_period + mod_phase)

        # Frequency drift: bounded random walk.
        drift += rng.gauss(0, 0.15) * math.sqrt(dt)
        drift = max(-person.freq_drift, min(person.freq_drift, drift))
        phase += 2 * math.pi * (person.base_freq + drift) * dt

        amp = person.amp * joint_scale * slow * burst_level * motion_scale
        tremor = amp * math.sin(phase)

        # Dyskinesia: smoothed random drift (irregular, slower than tremor).
        if person.dyskinesia:
            dysk_v += rng.gauss(0, 1.0) * math.sqrt(dt) * 8.0 - dysk_v * dt * 2.0
            dysk += dysk_v * dt * 60.0 - dysk * dt * 0.8
            dysk = max(-person.dyskinesia, min(person.dyskinesia, dysk))
            tremor += dysk * joint_scale

        value = clean[i] + tremor + rng.gauss(0, noise_std)
        out.shaky.append(int(round(value)) % MAX_STEPS)
        out.tremor.append(tremor)
        out.moving.append(moving)
    return out


# --------------------------------------------------------------- sessions

def generate_session(seconds: float = 120.0, joints: int = 8, seed: int = 0,
                     dyskinesia: bool = False, rate_hz: float = NOMINAL_RATE_HZ
                     ) -> tuple[Person, dict[int, TremorTrace]]:
    """One simulated person, all joints, shared timestamps."""
    rng = random.Random(seed)
    person = Person.random(rng, dyskinesia=dyskinesia)
    ts = sample_times(seconds, rng, rate_hz=rate_hz)
    traces = {}
    for motor_id in range(1, joints + 1):
        plan = clean_motion_plan(seconds, rng, start=rng.uniform(1200, 2900))
        clean = [clean_position(plan, t) for t in ts]
        traces[motor_id] = add_tremor(ts, clean, person, rng, joint_scale=rng.uniform(0.5, 1.2))
    return person, traces


def write_csv(path: str, traces: dict[int, TremorTrace]) -> None:
    ids = sorted(traces)
    ts = traces[ids[0]].t
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t"] + [f"m{i}_clean" for i in ids] + [f"m{i}_shaky" for i in ids])
        for k, t in enumerate(ts):
            w.writerow([f"{t:.4f}"]
                       + [f"{traces[i].clean[k]:.2f}" for i in ids]
                       + [traces[i].shaky[k] for i in ids])


def read_csv(path: str) -> dict[int, TremorTrace]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    ids = sorted({int(k[1:].split("_")[0]) for k in rows[0] if k != "t"})
    ts = [float(r["t"]) for r in rows]
    return {i: TremorTrace(t=ts, clean=[float(r[f"m{i}_clean"]) for r in rows],
                           shaky=[int(r[f"m{i}_shaky"]) for r in rows]) for i in ids}


# ------------------------------------------------------------- reporting

def _rms(xs: list[float]) -> float:
    return math.sqrt(sum(x * x for x in xs) / len(xs)) if xs else 0.0


def one_euro_report(traces: dict[int, TremorTrace]) -> dict[str, tuple[float, float]]:
    """RMS error vs clean, raw vs One Euro, split into holding and moving samples."""
    from tremor_filter import JointFilters

    jf = JointFilters()
    errs = {"hold": ([], []), "moving": ([], []), "all": ([], [])}
    for motor_id, tr in traces.items():
        for k, t in enumerate(tr.t):
            filt = jf.filter(motor_id, tr.shaky[k], t)
            raw_e = tr.shaky[k] - tr.clean[k]
            filt_e = filt - tr.clean[k]
            key = "moving" if tr.moving and tr.moving[k] else "hold"
            for bucket in (key, "all"):
                errs[bucket][0].append(raw_e)
                errs[bucket][1].append(filt_e)
    return {k: (_rms(r), _rms(f)) for k, (r, f) in errs.items()}


def main() -> None:
    p = argparse.ArgumentParser(description="Generate realistic synthetic tremor data.")
    p.add_argument("--seconds", type=float, default=120.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--joints", type=int, default=8)
    p.add_argument("--dyskinesia", action="store_true")
    p.add_argument("--csv", help="write the session to this CSV file")
    a = p.parse_args()

    person, traces = generate_session(a.seconds, a.joints, a.seed, a.dyskinesia)
    n = len(next(iter(traces.values())).t)
    print(f"person: tremor {person.base_freq:.1f} Hz (+-{person.freq_drift:.1f}), "
          f"amp {person.amp:.0f} steps, re-emerges after {person.reemerge_s:.1f}s, "
          f"dyskinesia {person.dyskinesia:.0f}")
    print(f"{a.joints} joints, {n} samples over {a.seconds:.0f}s")
    if a.csv:
        write_csv(a.csv, traces)
        print(f"wrote {a.csv}")

    print("\nOne Euro baseline (RMS error vs intended motion, steps):")
    for k, (raw, filt) in one_euro_report(traces).items():
        removed = 100 * (1 - filt / raw) if raw else 0.0
        print(f"  {k:7s} raw {raw:6.1f} -> one euro {filt:6.1f}  ({removed:+.0f}% error removed)")


if __name__ == "__main__":
    main()
