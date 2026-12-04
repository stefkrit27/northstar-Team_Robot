"""Results chart from a real-arm teleop log (tremor_teleop.py --log).

Fair comparison: the log is cut into 4-second moments, each in one mode. Moments are
grouped by how much the hand shook (4-8 Hz), and in each group we compare how much the
robot wobbled (its motion at 1.5-8 Hz) in raw vs remover mode. Left: one raw and one
remover moment with matching big hand shake, for the joint that shook most.
Saves <log>_chart.png (1600 x 900, for a slide).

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
RAW, REM = "#f47230", "#257de0"                 # validated pair: orange = raw, blue = remover
HAND = "#9c9c9c"                                # context line, not a series colour
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
WIN, STEP = 200, 25                             # 4 s moments, every 0.5 s
EDGES = [8, 15, 25, 40, 80]                     # hand shake groups (RMS steps, all joints)
BIG = 25                                        # "big shake" from here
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
    return mode, hand, robot


def clean(x):
    """Fill gaps, undo encoder wrap-around."""
    x = x.copy()
    bad = np.isnan(x)
    if bad.all():
        return np.zeros_like(x)
    if bad.any():
        x[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), x[~bad])
    d = np.diff(x)
    d[d > 2048] -= 4096
    d[d < -2048] += 4096
    return np.concatenate([[x[0]], x[0] + np.cumsum(d)])


def band(x, lo, hi):
    return signal.sosfiltfilt(signal.butter(4, [lo, hi], "bandpass", fs=RATE, output="sos"), x - x.mean())


def moments(mode, hand, robot):
    hand = {m: clean(x) for m, x in hand.items()}
    robot = {m: clean(x) for m, x in robot.items()}
    h_trem = {m: band(x, 4, 8) for m, x in hand.items()}
    h_slow = {m: band(x, 0.3, 1.5) for m, x in hand.items()}
    r_wob = {m: band(x, 1.5, 8) for m, x in robot.items()}
    rms = lambda d, s: float(np.sqrt(sum(np.mean(v[s:s + WIN] ** 2) for v in d.values())))
    out = []
    for s in range(50, len(mode) - WIN - 50, STEP):
        md = mode[s:s + WIN]
        if md[0] in ("raw", "remover") and (md == md[0]).all():
            out.append(dict(mode=md[0], start=s, hand=rms(h_trem, s), slow=rms(h_slow, s), robot=rms(r_wob, s)))
    return out, hand, robot, h_trem


def style(ax):
    ax.grid(axis="y", color=GRID, lw=1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(length=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("log")
    a = p.parse_args()

    mode, hand_raw, robot_raw = load(a.log)
    ms, hand, robot, h_trem = moments(mode, hand_raw, robot_raw)
    big = {md: [x["robot"] for x in ms if x["mode"] == md and x["hand"] >= BIG] for md in ("raw", "remover")}
    if not big["raw"] or not big["remover"]:
        raise SystemExit(f"need big-shake moments (hand >= {BIG} steps) in both raw and remover mode")
    r_raw, r_rem = np.median(big["raw"]), np.median(big["remover"])
    less = 100 * (1 - r_rem / r_raw)

    # Matching pair for the left panels: big shake, similar hand shake and hand motion.
    raws = [x for x in ms if x["mode"] == "raw" and x["hand"] >= BIG]
    rems = [x for x in ms if x["mode"] == "remover" and x["hand"] >= BIG]
    pr, pm = min(((r, m) for r in raws for m in rems),
                 key=lambda rm: abs(np.log(rm[0]["hand"] / rm[1]["hand"])) + abs(np.log((rm[0]["slow"] + 1) / (rm[1]["slow"] + 1))))
    joint = max(hand, key=lambda j: np.std(h_trem[j][pr["start"]:pr["start"] + WIN]) + np.std(h_trem[j][pm["start"]:pm["start"] + WIN]))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig = plt.figure(figsize=(16, 9), dpi=100)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], left=0.06, right=0.97, top=0.78, bottom=0.14, wspace=0.28)
    fig.text(0.06, 0.95, "Real robot arm: the bigger the tremor, the more the remover helps",
             fontsize=23, fontweight="bold", va="top")
    fig.text(0.06, 0.895, f"Big shakes: the robot wobbles {less:.0f}% less with the remover (median {r_raw * DEG:.2f}° → {r_rem * DEG:.2f}°). "
             "Small shakes: the arm's motors already absorb them.", fontsize=15, color=INK2, va="top")

    # Left: matched moments.
    tt = np.arange(WIN) / RATE
    curves = []
    for x in (pr, pm):
        s = x["start"]
        h, r = hand[joint][s:s + WIN], robot[joint][s:s + WIN]
        curves.append(((h - h.mean()) * DEG, (r - r.mean()) * DEG))
    lim = 1.12 * max(np.abs(c).max() for pair in curves for c in pair)
    axes = []
    for k, ((h, r), title, col, x) in enumerate(zip(curves, ["Raw (no filter)", "Tremor remover (key 3)"], [RAW, REM], [pr, pm])):
        ax = fig.add_subplot(gs[0, k], sharey=axes[0] if axes else None)
        axes.append(ax)
        ax.plot(tt, h, color=HAND, lw=1.4, label="Your hand")
        ax.plot(tt, r, color=col, lw=2.6, label="Robot arm")
        ax.set_title(title, loc="left", fontsize=17, fontweight="bold", pad=26)
        ax.text(0, 1.015, f"hand shake {x['hand'] * DEG:.1f}°, robot wobble {x['robot'] * DEG:.2f}°", transform=ax.transAxes,
                fontsize=12, color=INK2, va="bottom")
        ax.set_xlim(0, WIN / RATE)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel("seconds")
        style(ax)
        ax.legend(loc="lower left", frameon=False, fontsize=12, ncol=2)
    axes[0].set_ylabel(f"joint {joint} position (°, centred)")

    # Right: robot wobble by hand-shake group.
    ax = fig.add_subplot(gs[0, 2])
    labels, vals, counts = [], {"raw": [], "remover": []}, {"raw": [], "remover": []}
    for lo, hi in zip(EDGES, EDGES[1:]):
        labels.append(f"{lo * DEG:.1f}–{hi * DEG:.1f}°")
        for md in vals:
            sel = [x["robot"] for x in ms if x["mode"] == md and lo <= x["hand"] < hi]
            vals[md].append(np.median(sel) * DEG if sel else np.nan)
            counts[md].append(len(sel))
    xs = np.arange(len(labels))
    w = 0.38
    for md, col, off, name in (("raw", RAW, -w / 2 - 0.01, "Raw"), ("remover", REM, w / 2 + 0.01, "Remover")):
        ax.bar(xs + off, vals[md], w, color=col, label=name)
        for i, v in enumerate(vals[md]):
            if not np.isnan(v):
                ax.text(xs[i] + off, v, f"{v:.2f}", ha="center", va="bottom", fontsize=11, color=INK)
    ax.set_xticks(xs, labels)
    ax.set_xlabel("how much the hand shook (4–8 Hz)")
    ax.set_ylabel("robot wobble (°)")
    ax.set_title("Robot wobble vs hand shake", loc="left", fontsize=17, fontweight="bold", pad=26)
    ax.text(0, 1.015, "same hand shake, median of 4-second moments", transform=ax.transAxes, fontsize=12, color=INK2, va="bottom")
    ax.set_ylim(0, np.nanmax(vals["raw"] + vals["remover"]) * 1.2)
    style(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=12)

    n_raw, n_rem = (sum(x["mode"] == md for x in ms) for md in ("raw", "remover"))
    fig.text(0.06, 0.025, f"From {Path(a.log).name}: {n_raw} raw and {n_rem} remover moments of 4 s (overlapping, every 0.5 s); "
             f"big shake = at least {BIG * DEG:.1f}° ({len(big['raw'])} raw, {len(big['remover'])} remover moments).\n"
             "Wobble = robot motion at 1.5–8 Hz, all joints. Left: the raw and remover moments with the closest hand shake.",
             fontsize=10.5, color=INK2)
    out = Path(a.log).with_name(Path(a.log).stem + "_chart.png")
    fig.savefig(out, facecolor="white")
    print(f"saved {out}")
    print(f"big shakes: robot wobble raw {r_raw * DEG:.2f}° -> remover {r_rem * DEG:.2f}° ({less:.0f}% less); "
          f"moments raw {len(big['raw'])}, remover {len(big['remover'])}; joint {joint}")
    for i, lab in enumerate(labels):
        print(f"  hand {lab:12} raw {vals['raw'][i]:.2f}° (n={counts['raw'][i]})  remover {vals['remover'][i]:.2f}° (n={counts['remover'][i]})")


if __name__ == "__main__":
    main()
