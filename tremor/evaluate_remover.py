"""Compare raw vs One Euro vs tremor remover (+ hold smoothing) (Steps 7-8).

Simulated tremor (true clean motion known) and the real leader recordings.

Run from ~/hackathon-northstar/tremor:
    uv run --python 3.12 --no-project --with numpy --with scipy python evaluate_remover.py
    ... evaluate_remover.py --who sk2 sk3     # only some people's recordings
"""

import argparse
import glob
from pathlib import Path

import numpy as np
from scipy import signal

from remover import HOLD_SETTINGS, JointRemovers
from synth_tremor import generate_session
from tremor_filter import JointFilters

RECORDINGS = Path(__file__).resolve().parent.parent / "recordings"
RATE_HZ = 50.0
SHAKE_BAND = (4.0, 8.0)
SHAKE_LABELS = ("hold_shake", "move_shake", "mixed")
STEADY_LABELS = ("hold_steady", "move_steady", "reach_fast")

METHODS = {
    "raw": lambda: None,
    "one_euro": lambda: JointFilters(min_cutoff=1.0, beta=0.03),
    "remover": lambda: JointRemovers(),
    "remover+hold": lambda: JointRemovers(**HOLD_SETTINGS),
}


def apply(make, motor_id, ts, xs):
    jf = make()
    if jf is None:
        return np.asarray(xs, float)
    return np.array([jf.filter(motor_id, int(x), t) for t, x in zip(ts, xs)], float)


def rms(v):
    v = np.asarray(v, float)
    return float(np.sqrt(np.mean(v * v))) if len(v) else float("nan")


# ------------------------------------------------------------------ simulated
def simulated(methods, seeds=range(1, 7), seconds=120.0, joints=7):
    """RMS error vs the true clean motion, split into holding and moving."""
    errs = {m: {"hold": [], "moving": []} for m in methods}
    for seed in seeds:
        _, traces = generate_session(seconds, joints, seed, rate_hz=RATE_HZ)
        for motor_id, tr in traces.items():
            moving = np.array(tr.moving, bool)
            clean = np.array(tr.clean)
            for m, make in methods.items():
                e = apply(make, motor_id, tr.t, tr.shaky) - clean
                errs[m]["hold"].append(e[~moving])
                errs[m]["moving"].append(e[moving])
    return {m: {k: rms(np.concatenate(v)) for k, v in d.items()} for m, d in errs.items()}


# ------------------------------------------------------------------ real
def load_recording(path):
    """Leader recording as 50 Hz samples: the last row of each 20 ms Station cycle."""
    d = np.genfromtxt(path, delimiter=",", names=True)
    t = d["t"]
    keep = np.append(np.diff(t) > 0.005, True)
    cols = [c for c in d.dtype.names if c not in ("t", "m8")]   # m8 = gripper
    return t[keep], {int(c[1:]): d[c][keep].astype(int) for c in cols}


def band_rms(x, lo, hi):
    sos = signal.butter(4, [lo, hi], "bandpass", fs=RATE_HZ, output="sos")
    return rms(signal.sosfiltfilt(sos, x - x[0])[int(RATE_HZ):])   # skip the first second


def delay_ms(raw, out):
    """How far the output lags the input, from the cross-correlation of their speeds."""
    a, b = np.diff(raw), np.diff(out)
    if a.std() < 1.0:          # joint barely moved
        return None
    lags = range(-5, 16)
    cc = [np.dot(a[max(0, -k):len(a) - max(0, k)], b[max(0, k):len(b) - max(0, -k)]) for k in lags]
    i = int(np.argmax(cc))
    shift = float(lags[i])
    if 0 < i < len(cc) - 1:    # parabolic refinement between samples
        den = cc[i - 1] - 2 * cc[i] + cc[i + 1]
        if den:
            shift += 0.5 * (cc[i - 1] - cc[i + 1]) / den
    return 1000.0 * shift / RATE_HZ


def unwrap(x):
    dx = np.diff(x.astype(float))
    dx[dx > 2048] -= 4096
    dx[dx < -2048] += 4096
    return np.concatenate([[x[0]], x[0] + np.cumsum(dx)])


def real(methods, who=None):
    """Per label: % of 4-8 Hz shake removed, and how much steady moves were changed."""
    rows = []
    for path in sorted(glob.glob(str(RECORDINGS / "*.csv"))):
        name = Path(path).stem.split("_", 1)[1]
        label, person = name.rsplit("_", 1)
        if who and person not in who:
            continue
        ts, joints = load_recording(path)
        for m, make in methods.items():
            if m == "raw":
                continue
            shake_in = shake_out = 0.0
            changes, delays = [], []
            for motor_id, xs in joints.items():
                raw = unwrap(xs)
                out = unwrap(apply(make, motor_id, ts, xs).astype(int))
                shake_in += band_rms(raw, *SHAKE_BAND) ** 2
                shake_out += band_rms(out, *SHAKE_BAND) ** 2
                changes.append(out[int(RATE_HZ):] - raw[int(RATE_HZ):])
                d = delay_ms(raw, out)
                if d is not None:
                    delays.append(d)
            ch = np.concatenate(changes)
            rows.append(dict(label=label, who=person, method=m,
                             removed=100 * (1 - np.sqrt(shake_out / shake_in)) if shake_in else float("nan"),
                             change_rms=rms(ch), change_max=float(np.max(np.abs(ch))),
                             delay=float(np.median(delays)) if delays else float("nan")))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--who", nargs="*", help="only these people's recordings, e.g. sk2 sk3")
    p.add_argument("--no-sim", action="store_true")
    a = p.parse_args()

    if not a.no_sim:
        print("Simulated tremor: RMS error vs true motion (encoder steps, lower is better)")
        sim = simulated(METHODS)
        print(f"  {'method':12} {'holding':>8} {'moving':>8}")
        for m, s in sim.items():
            print(f"  {m:12} {s['hold']:8.1f} {s['moving']:8.1f}")

    rows = real(METHODS, a.who)
    print("\nReal recordings: shake removed (4-8 Hz) and change to the signal (steps)")
    print(f"  {'label':12} {'method':12} {'removed':>8} {'change rms':>11} {'change max':>11} {'delay ms':>9}")
    for label in SHAKE_LABELS + STEADY_LABELS + ("irregular",):
        for m in METHODS:
            sel = [r for r in rows if r["label"] == label and r["method"] == m]
            if not sel:
                continue
            print(f"  {label:12} {m:12} {np.mean([r['removed'] for r in sel]):7.0f}% "
                  f"{np.mean([r['change_rms'] for r in sel]):11.1f} {max(r['change_max'] for r in sel):11.0f} "
                  f"{np.nanmean([r['delay'] for r in sel]):9.0f}")


if __name__ == "__main__":
    main()
