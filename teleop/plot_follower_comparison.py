"""Plot measured follower positions from a tremor_teleop.py --compare log."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODES = (
    ("raw", "Raw", "#334155"),
    ("one_euro", "One Euro", "#2563eb"),
    ("remover", "Tremor remover", "#0f766e"),
)
WINDOW_SECONDS = 20


def plot_comparison(
    log_path: Path, output_path: Path, overlay: bool = False,
    show_leader: bool = False, leader_overlay: bool = False,
) -> None:
    samples = defaultdict(list)
    leader_samples = defaultdict(list)
    starts = {mode: i * WINDOW_SECONDS for i, (mode, _, _) in enumerate(MODES)}
    with log_path.open(newline="") as log:
        for row in csv.DictReader(log):
            mode = row["mode"]
            if mode not in starts:
                continue
            elapsed = float(row["t"]) - starts[mode]
            if 0 <= elapsed <= WINDOW_SECONDS:
                motor = int(row["motor"])
                if row["follower"]:
                    samples[motor, mode].append((elapsed, int(row["follower"])))
                if (show_leader or leader_overlay) and mode == "raw" and row["leader"]:
                    leader_samples[motor].append((elapsed, int(row["leader"])))

    missing = [title for mode, title, _ in MODES if not any(key[1] == mode for key in samples)]
    if missing:
        raise ValueError(f"No follower samples for {', '.join(missing)}. Supply a complete --compare log.")

    motors = sorted({motor for motor, _ in samples})
    columns = 2 if overlay else len(MODES)
    rows = (len(motors) + columns - 1) // columns if overlay and not show_leader else len(motors)
    fig, axes = plt.subplots(rows, columns, figsize=(12, (1.7 if show_leader else 2.2 if overlay else 1.4) * rows + 1.2),
                             sharex=True, sharey=False if overlay else "row",
                             squeeze=False, layout="constrained")
    title = "Measured follower position from the same leader trial" if overlay else "Measured follower position in three teleop modes"
    if show_leader or leader_overlay:
        title = "Recorded leader and measured follower movement"
    fig.suptitle(title, fontweight="bold")
    fig.supxlabel("Seconds since mode started")
    for row_index, motor in enumerate(motors):
        for column, (mode, title, color) in enumerate(MODES):
            if show_leader:
                ax = axes[row_index, 1]
            else:
                ax = axes.flat[row_index] if overlay else axes[row_index, column]
            points = samples.get((motor, mode))
            if points:
                times, positions = zip(*points)
                if leader_overlay:
                    positions = [position - positions[0] for position in positions]
                ax.plot(times, positions, color=color, linewidth=1, label=title, alpha=0.85)
            elif not overlay:
                ax.text(0.5, 0.5, "No samples", ha="center", transform=ax.transAxes)
            if show_leader:
                if row_index == 0:
                    ax.set_title("Measured follower")
            elif overlay:
                ax.set_title(f"Motor {motor}")
                ax.set_ylabel("Displacement (steps)" if leader_overlay else "Position (steps)")
            elif row_index == 0:
                ax.set_title(title)
            if not overlay and column == 0:
                ax.set_ylabel(f"Motor {motor}\n(steps)")
            ax.set_xlim(0, WINDOW_SECONDS)
            ax.set_xticks(range(0, WINDOW_SECONDS + 1, 5))
            ax.grid(alpha=0.25)
        if leader_overlay and leader_samples.get(motor):
            times, positions = zip(*leader_samples[motor])
            axes.flat[row_index].plot(
                times, [position - positions[0] for position in positions],
                color="#7c3aed", linestyle="--", linewidth=1.1, label="Leader",
            )
        if show_leader:
            ax = axes[row_index, 0]
            points = leader_samples.get(motor)
            if points:
                times, positions = zip(*points)
                ax.plot(times, positions, color="#7c3aed", linewidth=1)
            else:
                ax.text(0.5, 0.5, "No samples", ha="center", transform=ax.transAxes)
            if row_index == 0:
                ax.set_title("Recorded leader input")
            ax.set_ylabel(f"Motor {motor}\n(steps)")
            axes[row_index, 1].set_ylabel("Steps")
            ax.grid(alpha=0.25)
    if overlay and not show_leader:
        for ax in list(axes.flat)[len(motors):]:
            ax.set_visible(False)
    if overlay:
        handles = {line.get_label(): line for ax in axes.flat for line in ax.lines if not line.get_label().startswith("_")}
        labels = [title for _, title, _ in MODES]
        if leader_overlay and "Leader" in handles:
            labels.insert(0, "Leader")
        fig.legend([handles[label] for label in labels], labels,
                   loc="outside upper center", ncols=len(labels), frameon=False)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="CSV recorded with --compare")
    parser.add_argument("output", type=Path, help="output image path, such as comparison.png")
    parser.add_argument("--overlay", action="store_true", help="overlay modes from the same leader trial")
    leader_options = parser.add_mutually_exclusive_group()
    leader_options.add_argument("--leader", action="store_true", help="show the shared leader input beside the follower overlay")
    leader_options.add_argument("--leader-overlay", action="store_true", help="overlay leader and follower displacement")
    args = parser.parse_args()
    try:
        plot_comparison(args.log, args.output, args.overlay or args.leader or args.leader_overlay,
                        args.leader, args.leader_overlay)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Could not plot comparison: {error}\n")


if __name__ == "__main__":
    main()
