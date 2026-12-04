"""Tremor-stabilized teleop: leader -> follower with a live mode switch (Step 4).

Same as NormaCore's st3215-remote-teleop example (reused for reading the arms,
safety and sending commands), plus a filter on the leader positions:

    1   raw        (no filter)
    2   one euro   (classic smoothing, our baseline)
    3   remover    (our tremor remover + hold smoothing)
    r   forget the learned tremor and re-learn it (demo: watch it lock on)
    q   quit (follower torque turns off: hold the arm or rest it first)

All filters run all the time, so switching modes never makes the arm jump.
The AI brain (../brain) watches the leader and says what the hand is doing
(still / moving / shaking / irregular). Display only: it never moves the arm.

Usage (from ~/hackathon-northstar/teleop):
    uv run --python 3.12 --no-project python tremor_teleop.py \\
        --server localhost --leader-bus <LEADER_SERIAL> --follower-bus <FOLLOWER_SERIAL>

Options: --mode remover, --deadband 8, --log run.csv (records leader, filtered and
follower positions for the results slide).
"""

import argparse
import asyncio
import csv
import dataclasses
import logging
import os
import sys
import termios
import threading
import time
import tty
from bisect import bisect_right
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tremor"))
sys.path.insert(0, str(ROOT / "brain"))

from norma_path import add_norma_core_to_path  # noqa: E402

EXAMPLE = add_norma_core_to_path() / "software" / "station" / "examples" / "st3215-remote-teleop-py"
sys.path.insert(0, str(EXAMPLE))

from config import MAX_DATA_AGE_NS, TELEOP_REFRESH_INTERVAL_S, MotorConfig  # noqa: E402
from mirror import MotorState, ProtectionTable, compute_motor_command  # noqa: E402
from remover import HOLD_SETTINGS, JointRemovers  # noqa: E402
from tremor_filter import JointFilters  # noqa: E402

logger = logging.getLogger("tremor_teleop")

MODES = {"1": "raw", "2": "one_euro", "3": "remover"}
COMPARISON_SECONDS = 20
REPLAY_SETTLE_SECONDS = 3
GRIPPER_ID = 8          # never filter the gripper: it should open and close crisply
STATUS_INTERVAL_S = 1.0


class TremorTeleop:
    """Pure teleop logic, no network: leader states in, follower commands out."""

    def __init__(self, mode: str = "remover", config: MotorConfig | None = None, brain: bool = True):
        if mode not in MODES.values():
            raise ValueError(f"mode must be one of {list(MODES.values())}")
        self.mode = mode
        self.config = config or MotorConfig()
        self.protection = ProtectionTable()
        self.one_euro = JointFilters(min_cutoff=1.0, beta=0.03)
        self.remover = JointRemovers(**HOLD_SETTINGS)   # notch + hold smoothing
        self.last: dict[int, tuple[int, int]] = {}   # motor id -> (raw, sent) leader position
        self.brain = _load_brain() if brain else None  # display only

    def set_mode(self, mode: str) -> None:
        if mode not in MODES.values():
            raise ValueError(mode)
        self.mode = mode

    def relearn(self) -> None:
        self.remover.reset()
        if self.brain:
            self.brain.reset()

    def filtered_position(self, motor_id: int, position: int, t: float) -> int:
        """Run every filter (so they stay warm) and return the active mode's output."""
        if position == 0 or motor_id == GRIPPER_ID:
            return position                    # 0 = motor not reported yet
        smooth = self.one_euro.filter(motor_id, position, t)
        clean = self.remover.filter(motor_id, position, t)
        out = {"raw": position, "one_euro": smooth, "remover": clean}[self.mode]
        return out or 1                        # 0 means "not reported" downstream

    def tick(self, leader: dict[int, MotorState], follower: dict[int, MotorState], t: float) -> list:
        """Follower commands for one tick. t = leader timestamp (s); a repeated t is a repeated frame."""
        cmds = []
        for motor_id, leader_state in leader.items():
            sent = self.filtered_position(motor_id, leader_state.present_position, t)
            self.last[motor_id] = (leader_state.present_position, sent)
            follower_state = follower.get(motor_id)
            if follower_state is None:
                continue
            cmd = compute_motor_command(
                motor_id, dataclasses.replace(leader_state, present_position=sent),
                follower_state, self.protection.get(motor_id), self.config,
            )
            if cmd is not None:
                cmds.append(cmd)
        if self.brain:
            try:
                self.brain.update({m: s.present_position for m, s in leader.items()}, t)
            except Exception as e:  # noqa: BLE001  (the display must never stop the arm)
                logger.warning("AI brain off: %s", e)
                self.brain = None
        return cmds

    def status(self) -> str:
        line = f"mode={self.mode:8} deadband={self.config.deadband}"
        best = None
        for motor_id in self.last:
            hz, size, strength = self.remover.status(motor_id)
            if hz is not None and (best is None or size > best[2]):
                best = (motor_id, hz, size, strength)
        if best:
            m, hz, size, strength = best
            line += f" | strongest tremor m{m}: {hz:.1f} Hz, size {size:.0f}, remover strength {100 * strength:.0f}%"
        if self.brain:
            line += f" | AI sees: {self.brain.label()}"
        return line


def _load_brain():
    """The AI brain, or None if it can't load (teleop works without it)."""
    try:
        from tremor_brain import TremorBrain
        return TremorBrain()
    except Exception as e:  # noqa: BLE001
        logger.warning("AI brain off: %s", e)
        return None


def _keyboard(loop: asyncio.AbstractEventLoop, queue: asyncio.Queue) -> None:
    """Read line-based commands from redirected input."""
    for line in sys.stdin:
        loop.call_soon_threadsafe(queue.put_nowait, line.strip().lower())


@contextmanager
def _keyboard_input(queue: asyncio.Queue):
    loop = asyncio.get_running_loop()
    if not sys.stdin.isatty():
        threading.Thread(target=_keyboard, args=(loop, queue), daemon=True).start()
        yield
        return

    fd = sys.stdin.fileno()

    def read_keys():
        data = os.read(fd, 1024)
        if not data:
            loop.remove_reader(fd)
        for key in data.decode("ascii", errors="ignore").lower():
            if key in MODES or key in ("r", "q"):
                queue.put_nowait(key)

    settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd, termios.TCSANOW)
        loop.add_reader(fd, read_keys)
        yield
    finally:
        loop.remove_reader(fd)
        termios.tcsetattr(fd, termios.TCSANOW, settings)


def load_replay(path):
    """Sample the first 20 seconds of a leader recording at the teleop rate."""
    timestamps = []
    positions = []
    with open(path, newline="") as recording:
        for row in csv.DictReader(recording):
            timestamp = float(row["t"])
            if timestamps and timestamp < timestamps[-1]:
                raise ValueError("leader recording timestamps must be nondecreasing")
            timestamps.append(timestamp)
            positions.append({int(key[1:]): int(value) for key, value in row.items()
                              if key.startswith("m") and key[1:].isdigit()})
            if timestamp - timestamps[0] >= COMPARISON_SECONDS:
                break
    if not timestamps or timestamps[-1] - timestamps[0] < COMPARISON_SECONDS:
        raise ValueError("leader recording must cover at least 20 seconds")
    if not positions[0]:
        raise ValueError("leader recording needs motor columns such as m1 and m2")
    return [
        positions[bisect_right(timestamps, timestamps[0] + tick * TELEOP_REFRESH_INTERVAL_S) - 1]
        for tick in range(round(COMPARISON_SECONDS / TELEOP_REFRESH_INTERVAL_S))
    ]


async def run(args) -> None:
    from commands import send_motor_commands, set_torque
    from main import BusReader, _Throttle, _wait_for_first_frame
    from state import find_bus, parse_motor_state, resolve_bus_serial
    from software.station.shared.station_py import new_station_client

    replay_frames = load_replay(args.leader_trial) if args.leader_trial else None
    replay_tick = 0
    settle_ticks = round(REPLAY_SETTLE_SECONDS / TELEOP_REFRESH_INTERVAL_S)
    client = await new_station_client(args.server, logger)
    leader = BusReader(client, label="leader")
    follower = BusReader(client, label="follower")
    tasks = [asyncio.create_task(leader.run()), asyncio.create_task(follower.run())]
    await _wait_for_first_frame(leader)
    await _wait_for_first_frame(follower)
    leader_serial = resolve_bus_serial(leader.latest, args.leader_bus)
    follower_serial = resolve_bus_serial(follower.latest, args.follower_bus)
    fbus = find_bus(follower.latest, follower_serial)
    motor_ids = [m.get_id() for m in (fbus.get_motors() or [])] if fbus else []
    if not motor_ids:
        raise RuntimeError(f"follower bus {follower_serial} has no motors")

    config = MotorConfig(deadband=args.deadband)
    teleop = TremorTeleop(args.mode, config)
    keys: asyncio.Queue = asyncio.Queue()

    log_file = open(args.log, "w", newline="") if args.log else None
    log = csv.writer(log_file) if log_file else None
    if log:
        log.writerow(["t", "mode", "motor", "leader", "sent", "follower"])

    print(__doc__.split("Usage")[0])
    await set_torque(client, follower_serial, motor_ids, enable=True)
    status = _Throttle(STATUS_INTERVAL_S)
    stale = _Throttle()
    comparison_start = time.monotonic()
    comparison_modes = tuple(MODES.values())
    comparison_index = None
    try:
        with _keyboard_input(keys):
            while True:
                tick_start = time.monotonic()
                elapsed = tick_start - comparison_start
                if args.compare and log and replay_frames is None:
                    index = int(elapsed // COMPARISON_SECONDS)
                    if index >= len(comparison_modes):
                        log_file.flush()
                        log = None
                        print(">>> Capture complete. Rest or support the follower, then press q.", flush=True)
                    elif index != comparison_index:
                        comparison_index = index
                        teleop.set_mode(comparison_modes[index])
                        print(f">>> Recording {teleop.mode} for {COMPARISON_SECONDS} seconds", flush=True)
                while not keys.empty():
                    k = keys.get_nowait()
                    if k in MODES and not (args.compare and log):
                        teleop.set_mode(MODES[k])
                        print(f">>> mode: {teleop.mode}")
                    elif k == "r" and not (args.compare and log):
                        teleop.relearn()
                        print(">>> tremor forgotten, re-learning")
                    elif k == "q":
                        return
                now = time.monotonic_ns()
                if now - leader.latest_stamp_ns > MAX_DATA_AGE_NS or now - follower.latest_stamp_ns > MAX_DATA_AGE_NS:
                    if stale.ready():
                        logger.warning("stale data from Station, skipping")
                elif replay_frames is None or log:
                    lbus = find_bus(leader.latest, leader_serial)
                    fbus = find_bus(follower.latest, follower_serial)
                    if lbus is not None and fbus is not None:
                        stamp = lbus.get_system_stamp_ns() or leader.latest_stamp_ns
                        t = stamp / 1e9
                        lstates = {m.get_id(): parse_motor_state(m) for m in (lbus.get_motors() or [])}
                        fstates = {m.get_id(): parse_motor_state(m) for m in (fbus.get_motors() or [])}
                        log_time = elapsed if args.compare else t
                        record_tick = True
                        if replay_frames is not None:
                            mode_index, phase_tick = divmod(replay_tick, settle_ticks + len(replay_frames))
                            if phase_tick == 0:
                                teleop.set_mode(comparison_modes[mode_index])
                                teleop.relearn()
                                print(f">>> Returning to the starting pose for {teleop.mode}", flush=True)
                            sample_tick = phase_tick - settle_ticks
                            if sample_tick == 0:
                                print(f">>> Replaying {teleop.mode} for {COMPARISON_SECONDS} seconds", flush=True)
                            frame = replay_frames[max(0, sample_tick)]
                            lstates = {
                                motor_id: dataclasses.replace(state, present_position=frame[motor_id])
                                for motor_id, state in lstates.items() if motor_id in frame
                            }
                            t = replay_tick * TELEOP_REFRESH_INTERVAL_S
                            log_time = mode_index * COMPARISON_SECONDS + sample_tick * TELEOP_REFRESH_INTERVAL_S
                            record_tick = sample_tick >= 0
                            replay_tick += 1
                        cmds = teleop.tick(lstates, fstates, t)
                        if cmds:
                            await send_motor_commands(client, follower_serial, cmds)
                        if log and record_tick:
                            for mid, (raw, sent) in teleop.last.items():
                                fs = fstates.get(mid)
                                log.writerow([f"{log_time:.4f}", teleop.mode, mid, raw, sent, fs.present_position if fs else ""])
                        if replay_frames is not None and replay_tick == len(comparison_modes) * (settle_ticks + len(replay_frames)):
                            log_file.flush()
                            log = None
                            print(">>> Replay complete. Rest or support the follower, then press q.", flush=True)
                if status.ready():
                    print(teleop.status())
                sleep = TELEOP_REFRESH_INTERVAL_S - (time.monotonic() - tick_start)
                await asyncio.sleep(max(0.0, sleep))
    finally:
        for task in tasks:
            task.cancel()
        if log_file:
            log_file.close()
        await set_torque(client, follower_serial, motor_ids, enable=False)
        print("Follower torque off.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", default="localhost", help="Station address (both arms on one Station)")
    p.add_argument("--leader-bus", required=True, help="leader serial (record_arm.py --list)")
    p.add_argument("--follower-bus", required=True, help="follower serial")
    p.add_argument("--mode", default="raw", choices=list(MODES.values()), help="mode at start")
    p.add_argument("--deadband", type=int, default=MotorConfig().deadband,
                   help="ignore leader moves smaller than this many steps (default 20)")
    p.add_argument("--log", help="CSV file to record leader / sent / follower positions")
    p.add_argument("--compare", action="store_true", help="record 20 seconds each of raw, One Euro and remover")
    p.add_argument("--leader-trial", type=Path, help="replay the first 20 seconds of this leader CSV in each mode")
    args = p.parse_args()
    if args.leader_trial:
        args.compare = True
    if args.compare and not args.log:
        p.error("--compare requires --log")
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        pass
    except (RuntimeError, TimeoutError, OSError, ValueError, KeyError) as e:
        print(f"FAIL: {e}")
        print("Check: Station running (--server), arms powered, bus serials from record_arm.py --list.")
        sys.exit(1)


if __name__ == "__main__":
    main()
