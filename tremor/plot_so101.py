"""Plot raw and filtered SO101 experiment targets and report sample timing."""

import argparse
import csv
import math
import statistics
from bisect import bisect_left, bisect_right
from pathlib import Path

from so101_experiment import ARM, GRIPPER, MODES
from tremor_filter import OneEuroFilter

PLOTS = [(joint.removesuffix(".pos"), "deg") for joint in ARM]
GRIPPER_PLOT = (GRIPPER.removesuffix(".pos"), "pct")
ALL_PLOTS = (*PLOTS, GRIPPER_PLOT)
LIVE_TRACES = (
    ("raw", "Leader input", "#505050", "-"),
    ("filtered", "Filtered target", "#0072b2", "--"),
    ("sent", "Command sent", "#d55e00", "-."),
    ("measured", "Follower measured", "#007e60", ":"),
)
CONSTRAINTS = (
    ("range", "Calibrated range", "#874389"),
    ("slew", "Slew rate", "#b25300"),
    ("relative", "Relative target", "#0072b2"),
)
CUTOFF_SWEEP = ((0.5, 0), (1.0, 0), (2.0, 0))
BETA_SWEEP = ((1.0, 0), (1.0, 0.01), (1.0, 0.03))
SWEEPS = (
    (CUTOFF_SWEEP, "Minimum cutoff at beta = 0", ("0.5 Hz", "1.0 Hz", "2.0 Hz")),
    (BETA_SWEEP, "Beta at minimum cutoff = 1 Hz", ("0", "0.01", "0.03")),
)
STYLES = {
    (0.5, 0): ("#0072b2", "--"),
    (1.0, 0): ("#d55e00", "-"),
    (2.0, 0): ("#007e60", "-."),
    (1.0, 0.01): ("#0072b2", "--"),
    (1.0, 0.03): ("#007e60", "-."),
}


def load_samples(path, *, live=False):
    streams = [trace[0] for trace in LIVE_TRACES] if live else ("raw", "filtered")
    columns = ["t_s"] + [
        f"{stream}_{joint}_{unit}"
        for joint, unit in ALL_PLOTS
        for stream in streams
    ]
    samples = {column: [] for column in columns}
    required = set(columns)
    if live:
        required.add("mode")
        valid_flags = {
            f"{joint}.pos:{kind}" for joint, _ in ALL_PLOTS for kind, _, _ in CONSTRAINTS
        }
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or [])
        missing = required - fields
        if missing:
            raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
        has_limits = live and "limits" in fields
        if has_limits:
            samples["limits"] = []
        for row in reader:
            if live:
                mode = row["mode"]
                if mode not in MODES or mode != samples.setdefault("mode", mode):
                    raise ValueError(f"Expected a single live mode at CSV line {reader.line_num}")
            if has_limits:
                if row["limits"] is None:
                    raise ValueError(f"Missing limits field at CSV line {reader.line_num}")
                flags = set(row["limits"].split())
                if unknown := flags - valid_flags:
                    raise ValueError(
                        f"Unknown constraint at CSV line {reader.line_num}: {', '.join(sorted(unknown))}"
                    )
                samples["limits"].append(flags)
            for column in columns:
                try:
                    value = float(row[column])
                except (TypeError, ValueError):
                    raise ValueError(f"Invalid {column} at CSV line {reader.line_num}") from None
                if not math.isfinite(value):
                    raise ValueError(f"Non-finite {column} at CSV line {reader.line_num}")
                samples[column].append(value)

    times = samples["t_s"]
    if len(times) < 2:
        raise ValueError("At least two samples are required to measure timing")
    for line, (before, after) in enumerate(zip(times, times[1:]), start=3):
        if after <= before:
            raise ValueError(f"Timestamp must increase at CSV line {line}")
    return samples


def report_timing(times):
    intervals = [after - before for before, after in zip(times, times[1:])]
    span = times[-1] - times[0]
    median = statistics.median(intervals)
    longest = max(intervals)
    longest_index = intervals.index(longest)
    threshold = 1.5 * median
    gaps = [(i, dt) for i, dt in enumerate(intervals) if dt > threshold]

    print(f"{len(times)} samples over {span:.3f} s")
    print(f"Measured sample rate: {len(intervals) / span:.2f} Hz")
    print(
        f"Sample intervals (min / median / max): "
        f"{min(intervals) * 1000:.3f} / {median * 1000:.3f} / {longest * 1000:.3f} ms"
    )
    print(
        f"Longest interval: {times[longest_index]:.6f}–"
        f"{times[longest_index + 1]:.6f} s elapsed"
    )
    print(f"Timing gaps above 1.5 × median ({threshold * 1000:.3f} ms): {len(gaps)}")
    for index, interval in gaps:
        print(f"  {times[index]:.6f}–{times[index + 1]:.6f} s: {interval * 1000:.3f} ms")


def draw_target(ax, samples, joint, unit):
    ax.plot(samples["t_s"], samples[f"raw_{joint}_{unit}"],
            color="#2a60a5", linewidth=1.6, label="Raw input")
    ax.plot(samples["t_s"], samples[f"filtered_{joint}_{unit}"],
            color="#b64717", linewidth=1.4, linestyle="--", label="Filtered target")
    ax.set_title(joint.replace("_", " ").capitalize(), loc="left")
    ax.set_ylabel("Degrees (°)" if unit == "deg" else "Position (%)")
    ax.grid(alpha=0.25)
    ax.margins(x=0)


def write_plots(path, samples):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    arm, axes = plt.subplots(len(PLOTS), 1, sharex=True, figsize=(10, 10), layout="constrained")
    arm.suptitle(f"SO101 arm joints · {path.stem}", fontsize=15)
    for ax, (joint, unit) in zip(axes, PLOTS):
        draw_target(ax, samples, joint, unit)
    axes[0].legend(loc="upper left")
    axes[-1].set_xlabel("Elapsed time (s)")

    gripper, ax = plt.subplots(figsize=(10, 3.2), layout="constrained")
    draw_target(ax, samples, *GRIPPER_PLOT)
    ax.set_title(f"SO101 gripper · {path.stem}", loc="left")
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    ax.set_xlabel("Elapsed time (s)")
    ax.legend(loc="upper left")

    for figure, suffix in ((arm, "arm"), (gripper, "gripper")):
        output = path.with_name(f"{path.stem}_{suffix}.png")
        figure.savefig(output, dpi=160)
        plt.close(figure)
        print(f"Saved {output}")


def write_live_plots(recordings):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    count = len(recordings)
    positions, position_axes = plt.subplots(
        len(ALL_PLOTS), count, sharex=True, sharey="row", squeeze=False,
        figsize=(7 * count + 1, 13), layout="constrained",
    )
    constraints = None
    if any("limits" in samples for _, samples in recordings):
        constraints, constraint_axes = plt.subplots(
            1, count, sharex=True, sharey=True, squeeze=False,
            figsize=(7 * count + 1, 4.5), layout="constrained",
        )
    for column, (path, samples) in enumerate(recordings):
        times = samples["t_s"]
        mode = samples["mode"]
        for row, (joint, unit) in enumerate(ALL_PLOTS):
            ax = position_axes[row, column]
            for name, label, color, linestyle in LIVE_TRACES:
                ax.plot(times, samples[f"{name}_{joint}_{unit}"],
                        label=label, color=color, linestyle=linestyle, linewidth=1.5)
            if column == 0:
                units = "%" if unit == "pct" else "°"
                ax.set_ylabel(f"{joint.replace('_', ' ').capitalize()} ({units})")
            ax.grid(alpha=0.25)
        position_axes[0, column].set_title(f"{mode.capitalize()} · {path.stem}")
        position_axes[-1, column].set_xlabel("Elapsed time (s)")

        if constraints is None:
            continue
        ax = constraint_axes[0, column]
        ax.set_xlabel("Elapsed time (s)")
        if "limits" not in samples:
            ax.set_title(f"{mode.capitalize()} · no constraint log")
            continue
        for lane, (joint, _) in enumerate(ALL_PLOTS):
            for offset, (kind, _, color) in enumerate(CONSTRAINTS):
                flag = f"{joint}.pos:{kind}"
                active = [t for t, flags in zip(times, samples["limits"]) if flag in flags]
                ax.eventplot(active, lineoffsets=lane + (offset - 1) * 0.25,
                             linelengths=0.22, colors=color, linewidths=1.4)
        labels = [joint.replace("_", " ").capitalize() for joint, _ in ALL_PLOTS]
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.grid(axis="x", alpha=0.25)
        for separator in range(len(labels) - 1):
            ax.axhline(separator + 0.5, color="#dddddd", linewidth=0.8)
        flagged = sum(bool(flags) for flags in samples["limits"])
        ax.set_title(f"{mode.capitalize()} · {flagged}/{len(times)} samples flagged")
        print(f"{path.name}: {flagged}/{len(times)} samples flagged by at least one constraint")

    time_bounds = (0, max(samples["t_s"][-1] for _, samples in recordings))
    position_axes[0, 0].set_xlim(time_bounds)
    positions.legend(*position_axes[0, 0].get_legend_handles_labels(),
                     loc="outside upper center", ncol=4, frameon=False)
    figures = [(positions, "positions")]
    if constraints is not None:
        constraint_axes[0, 0].set_xlim(time_bounds)
        constraints.legend(
            handles=[Line2D([], [], color=color, label=label, linewidth=2)
                     for _, label, color in CONSTRAINTS],
            loc="outside upper center", ncol=3, frameon=False,
        )
        figures.append((constraints, "constraints"))
    first_path = recordings[0][0]
    stem = "_vs_".join(path.stem for path, _ in recordings)
    for figure, suffix in figures:
        output = first_path.with_name(f"{stem}_live_{suffix}.png")
        figure.savefig(output, dpi=160)
        plt.close(figure)
        print(f"Saved {output}")


def replay_targets(samples):
    replay = {}
    for joint, unit in PLOTS:
        raw = samples[f"raw_{joint}_{unit}"]
        replay[joint] = {}
        for cutoff, beta in dict.fromkeys(CUTOFF_SWEEP + BETA_SWEEP):
            smooth = OneEuroFilter(min_cutoff=cutoff, beta=beta, d_cutoff=1.0)
            replay[joint][cutoff, beta] = [
                smooth(value, timestamp) for value, timestamp in zip(raw, samples["t_s"])
            ]
    return replay


def zoom_window(samples, requested):
    times = samples["t_s"]
    event_time = None
    if requested is not None:
        start, end = requested
        if not times[0] <= start < end <= times[-1]:
            raise ValueError(f"--zoom must be inside {times[0]:.6f}–{times[-1]:.6f} s")
        label = "Selected window"
    else:
        # Compare raw displacement over 0.35 s on either side of each sample.
        reversal = (0.0, 0, "")
        stop = (0.0, 0, "")
        for i, t in enumerate(times):
            before = bisect_right(times, t - 0.35) - 1
            after = bisect_left(times, t + 0.35)
            if before < 0 or after == len(times):
                continue
            for joint, unit in PLOTS:
                raw = samples[f"raw_{joint}_{unit}"]
                incoming = raw[i] - raw[before]
                outgoing = raw[after] - raw[i]
                if incoming * outgoing < 0:
                    reversal = max(reversal, (min(abs(incoming), abs(outgoing)), i, joint))
                if abs(outgoing) <= 0.15 * abs(incoming):
                    stop = max(stop, (abs(incoming), i, joint))
        if reversal[0] > 0:
            event_time = times[reversal[1]]
            label = f"{reversal[2].replace('_', ' ').capitalize()} raw direction reversal"
        elif stop[0] > 0:
            event_time = times[stop[1]]
            label = f"{stop[2].replace('_', ' ').capitalize()} raw slowdown"
        else:
            label = "Midpoint window"
        center = event_time if event_time is not None else (times[0] + times[-1]) / 2
        start, end = max(times[0], center - 1), min(times[-1], center + 1)

    left, right = bisect_left(times, start), bisect_right(times, end)
    if right - left < 2:
        raise ValueError("Zoom window must contain at least two samples")
    return start, end, slice(left, right), label, event_time


def write_replay_plots(path, samples, requested_zoom):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    replay = replay_targets(samples)
    start, end, selection, label, event_time = zoom_window(samples, requested_zoom)

    def comparison(rows, title, suffix, bounds=None, marker=None):
        fig, axes = plt.subplots(
            len(PLOTS), 2, sharex=True, sharey="row",
            figsize=(14, 12), layout="constrained",
        )
        fig.suptitle(title)
        times = samples["t_s"][rows]
        for (joint, unit), axes_row in zip(PLOTS, axes):
            raw = samples[f"raw_{joint}_{unit}"][rows]
            axes_row[0].set_ylabel(f"{joint.replace('_', ' ').capitalize()} (°)")
            for ax, (settings, _, labels) in zip(axes_row, SWEEPS):
                if marker is not None:
                    ax.axvline(marker, color="#8a8a8a", linestyle=":", linewidth=1)
                ax.plot(times, raw, color="#515151", linewidth=1.2, label="Raw input")
                for setting, text in zip(settings, labels):
                    color, linestyle = STYLES[setting]
                    ax.plot(
                        times, replay[joint][setting][rows],
                        color=color, linestyle=linestyle, linewidth=1.5, label=text,
                    )
                ax.grid(alpha=0.25)
                ax.set_xlim(bounds or (times[0], times[-1]))
        for ax, (_, heading, _) in zip(axes[0], SWEEPS):
            ax.legend(
                title=heading, ncol=4, frameon=False,
                loc="lower center", bbox_to_anchor=(0.5, 1.01),
            )
        for ax in axes[-1]:
            ax.set_xlabel("Elapsed time (s)")
        output = path.with_name(f"{path.stem}_{suffix}.png")
        fig.savefig(output, dpi=160)
        plt.close(fig)
        print(f"Saved {output}")

    comparison(
        slice(None), f"SO101 One Euro replay · {path.stem} · derivative cutoff 1 Hz",
        "replay",
    )
    comparison(
        selection, f"{label} · {start:.3f}–{end:.3f} s · derivative cutoff 1 Hz",
        "replay_zoom", (start, end), event_time,
    )
    print(f"Zoom: {label}, {start:.3f}–{end:.3f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="+", help="SO101 experiment CSV")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--replay", action="store_true", help="Compare One Euro settings offline")
    modes.add_argument("--live", action="store_true", help="Plot one or two live recordings offline")
    parser.add_argument(
        "--zoom", nargs=2, type=float, metavar=("START", "END"),
        help="Override the replay zoom with elapsed times in seconds",
    )
    args = parser.parse_args()
    if args.zoom is not None and not args.replay:
        parser.error("--zoom requires --replay")
    if len(args.csv) > (2 if args.live else 1):
        parser.error("Provide one CSV, or up to two with --live")
    try:
        if args.live:
            recordings = [(path, load_samples(path, live=True)) for path in args.csv]
            for path, samples in recordings:
                print(f"{path.name} ({samples['mode']} live run)")
                report_timing(samples["t_s"])
            write_live_plots(recordings)
            return
        path = args.csv[0]
        samples = load_samples(path)
        report_timing(samples["t_s"])
        if args.replay:
            write_replay_plots(path, samples, args.zoom)
        else:
            write_plots(path, samples)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
