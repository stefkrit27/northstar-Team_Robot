"""Results chart from a real-arm teleop log (tremor_teleop.py --log).

Takes the longest raw stretch and the longest remover stretch of the log and shows,
for the joint that shook most, your hand (leader) vs the robot (follower), plus the
shake size over all joints. Saves <log>_chart.png (1600 x 900, for a slide).

Run from ~/hackathon-northstar/teleop:
    uv run --python 3.12 --no-project --with numpy --with scipy --with matplotlib python plot_arm_log.py final.csv
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import signal  # noqa: E402

RATE = 50.0
DEG = 360 / 4096
HAND, ROBOT = "#f47230", "#257de0"          # validated pair (orange / blue)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SHOW_S = 4.0                                # seconds of motion shown per panel
GRIPPER = 8


def load(path):
    rows = list(csv.DictReader(open(path)))
    ts = sorted({float(r["t"]) for r in rows})
    idx = {t: i for i, t in enumerate(ts)}
    motors = sorted({int(r["motor"]) for r in rows} - {GRIPPER})
    n = len(ts)
    hand = {m: np.full(n, np.nan) for m in motors}
    robot = {m: np.full(n, np.nan) for m in motors}
    mode = np.empty(n, dtype=object)
    for r in rows:
        i, m = idx[float(r["t"])], int(r["motor"])
        mode[i] = r["mode"]
        if m in hand:
            hand[m][i] = float(r["leader"])
            robot[m][i] = float(r["follower"]) if r["follower"] else np.nan
    return np.array(ts), mode, hand, robot


def unwrap(x):
    d = np.diff(x)
    d[d > 2048] -= 4096
    d[d < -2048] += 4096
    return np.concatenate([[x[0]], x[0] + np.cumsum(d)])


def shake(x):
    """4-8 Hz part of a position signal (steps)."""
    sos = signal.butter(4, [4, 8], "bandpass", fs=RATE, output="sos")
    x = unwrap(x)
    return signal.sosfiltfilt(sos, x - x.mean())


def longest(mode, name):
    best, start = (0, 0), None
    for i in range(len(mode) + 1):
        inside = i < len(mode) and mode[i] == name
        if inside and start is None:
            start = i
        if not inside and start is not None:
            best = max(best, (start, i), key=lambda s: s[1] - s[0])
            start = None
    return slice(*best)


def total_shake(seg, hand, robot, trim=25):
    h = r = 0.0
    for m in hand:
        x, y = hand[m][seg], robot[m][seg]
        if len(x) < 4 * trim or np.isnan(x).any() or np.isnan(y).any():
            continue
        h += np.mean(shake(x)[trim:-trim] ** 2)
        r += np.mean(shake(y)[trim:-trim] ** 2)
    return np.sqrt(h), np.sqrt(r)


def busiest_window(x, n):
    """Start index of the n-sample window with the most hand shake."""
    e = np.convolve(shake(x) ** 2, np.ones(n), "valid")
    return int(np.argmax(e[25:-25])) + 25 if len(e) > 50 else 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("log")
    p.add_argument("--joint", type=int, help="joint to plot (default: the one your hand shook most)")
    a = p.parse_args()

    t, mode, hand, robot = load(a.log)
    raw, rem = longest(mode, "raw"), longest(mode, "remover")
    if raw.stop - raw.start < 4 * RATE or rem.stop - rem.start < 4 * RATE:
        raise SystemExit("need at least 4 s of raw and 4 s of remover in the log")

    joint = a.joint or max(hand, key=lambda m: np.std(shake(hand[m][raw])[25:-25]))
    h_raw, r_raw = total_shake(raw, hand, robot)
    h_rem, r_rem = total_shake(rem, hand, robot)
    less = 100 * (1 - r_rem / r_raw) if r_raw else 0.0

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig = plt.figure(figsize=(16, 9), dpi=100)
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.62], height_ratios=[0.08, 1],
                          left=0.06, right=0.95, top=0.86, bottom=0.11, wspace=0.3, hspace=0.05)
    fig.text(0.06, 0.95, "Real robot arm: the remover keeps the robot steady while the hand shakes",
             fontsize=22, fontweight="bold", va="top")
    fig.text(0.06, 0.905, f"Shake reaching the robot (4–8 Hz, all joints): raw {r_raw * DEG:.2f}° → remover "
             f"{r_rem * DEG:.2f}°, {less:.0f}% less.  Hand shake: {h_raw * DEG:.2f}° / {h_rem * DEG:.2f}°.",
             fontsize=14, color=INK2, va="top")

    n = int(SHOW_S * RATE)
    axes, lim = [], 0.0
    curves = []
    for seg in (raw, rem):
        x, y = unwrap(hand[joint][seg]), unwrap(robot[joint][seg])
        s = busiest_window(x, n)
        x, y = x[s:s + n], y[s:s + n]
        curves.append(((x - x.mean()) * DEG, (y - y.mean()) * DEG))
        lim = max(lim, np.abs(curves[-1][0]).max(), np.abs(curves[-1][1]).max())
    tt = np.arange(n) / RATE
    for k, (title, (x, y)) in enumerate(zip(["Raw (no filter)", "Tremor remover (key 3)"], curves)):
        ax = fig.add_subplot(gs[1, k], sharey=axes[0] if axes else None)
        axes.append(ax)
        ax.plot(tt, x, color=HAND, lw=1.6, label="Your hand (leader)")
        ax.plot(tt, y, color=ROBOT, lw=2.4, label="Robot arm (follower)")
        ax.set_title(title, loc="left", fontsize=16, fontweight="bold", pad=10)
        ax.set_xlabel("seconds")
        ax.set_xlim(0, SHOW_S)
        ax.set_ylim(-1.15 * lim, 1.15 * lim)
        ax.grid(axis="y", color=GRID, lw=1)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(length=0)
    axes[0].set_ylabel(f"joint {joint} position (°, centred)")
    axes[0].legend(loc="upper left", frameon=False, fontsize=13, ncol=2, bbox_to_anchor=(0, 1.0))

    # Shake size bars: hand vs robot, raw vs remover.
    ax = fig.add_subplot(gs[1, 2])
    xs = np.arange(2)
    w = 0.36
    hv, rv = [h_raw * DEG, h_rem * DEG], [r_raw * DEG, r_rem * DEG]
    ax.bar(xs - w / 2 - 0.01, hv, w, color=HAND, label="Your hand")
    ax.bar(xs + w / 2 + 0.01, rv, w, color=ROBOT, label="Robot arm")
    for i in range(2):
        ax.text(xs[i] - w / 2 - 0.01, hv[i], f"{hv[i]:.2f}°", ha="center", va="bottom", fontsize=12, color=INK)
        ax.text(xs[i] + w / 2 + 0.01, rv[i], f"{rv[i]:.2f}°", ha="center", va="bottom", fontsize=12, color=INK)
    ax.set_xticks(xs, ["Raw", "Remover"])
    ax.set_title("Shake size, all joints", loc="left", fontsize=16, fontweight="bold", pad=10)
    ax.set_ylim(0, max(hv + rv) * 1.18)
    ax.grid(axis="y", color=GRID, lw=1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(length=0)
    ax.legend(loc="upper right", frameon=False, fontsize=12)

    fig.text(0.06, 0.03, f"From {Path(a.log).name}: {(raw.stop - raw.start) / RATE:.0f} s raw, "
             f"{(rem.stop - rem.start) / RATE:.0f} s remover. Left: the {SHOW_S:.0f} s with the most hand shake in each.",
             fontsize=11, color=INK2)
    out = Path(a.log).with_name(Path(a.log).stem + "_chart.png")
    fig.savefig(out, facecolor="white")
    print(f"saved {out}")
    print(f"joint {joint}; robot shake raw {r_raw * DEG:.2f}° -> remover {r_rem * DEG:.2f}° ({less:.0f}% less); "
          f"hand {h_raw * DEG:.2f}° / {h_rem * DEG:.2f}°")


if __name__ == "__main__":
    main()
