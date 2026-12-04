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
follower positions for the results slide), --responsive (see RESPONSIVE below),
--live live.json (writes what the AI and shake meter see, for live_window.py).
"""

import argparse
import asyncio
import csv
import dataclasses
import json
import logging
import math
import os
import sys
import termios
import threading
import time
import tty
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
GRIPPER_ID = 8          # never filter the gripper: it should open and close crisply
STATUS_INTERVAL_S = 1.0
LIVE_INTERVAL_S = 0.1   # --live file refresh (live_window.py reads it)
# The stock teleop gives small moves a very low acceleration (about 6 of 100), so the
# follower physically can't follow a 4-8 Hz shake: it hides tremor by being sluggish
# for every small move. --responsive gives small moves full acceleration, so raw shows
# the real shake and the remover has to do the work.
RESPONSIVE = dict(min_speed=1500, min_accel=100)


class ShakeMeter:
    """Live size of the 4-8 Hz shake in one signal (RMS steps over about the last second).

    One band-pass filter per joint; the joints add up. Shows where shake comes from:
    the leader (your hand), what we send, and what the follower really does.
    """

    F0, Q, TAU_S = 5.66, 1.41, 1.0      # centre of 4-8 Hz, its width, averaging time

    def __init__(self):
        self.state: dict[int, list[float]] = {}   # motor id -> [last raw, unwrapped, x1, x2, y1, y2, mean square]
        self.t: float | None = None

    def update(self, values: dict[int, int], t: float) -> None:
        if self.t is not None and t <= self.t:
            return
        dt = 0.02 if self.t is None else min(t - self.t, 0.1)
        self.t = t
        w0 = 2 * math.pi * self.F0 * dt
        alpha = math.sin(w0) / (2 * self.Q)
        c = math.cos(w0)
        b0, a1, a2 = alpha / (1 + alpha), -2 * c / (1 + alpha), (1 - alpha) / (1 + alpha)
        k = 1 - math.exp(-dt / self.TAU_S)
        for m, raw in values.items():
            if not raw:
                continue
            st = self.state.get(m)
            if st is None:
                self.state[m] = [raw, float(raw), float(raw), float(raw), 0.0, 0.0, 0.0]
                continue
            x = st[1] + (raw - st[0] + 2048) % 4096 - 2048
            y = b0 * x - b0 * st[3] - a1 * st[4] - a2 * st[5]   # RBJ band-pass, 0 dB peak
            st[0], st[1], st[3], st[2], st[5], st[4] = raw, x, st[2], x, st[4], y
            st[6] += k * (y * y - st[6])

    def size(self) -> float:
        return math.sqrt(sum(st[6] for st in self.state.values()))


class TremorTeleop:
    """Pure teleop logic, no network: leader states in, follower commands out."""

    def __init__(
        self, mode: str = "remover", config: MotorConfig | None = None, brain: bool = True,
        *, strong_filtering: bool = False,
    ):
        if mode not in MODES.values():
            raise ValueError(f"mode must be one of {list(MODES.values())}")
        self.mode = mode
        self.config = config or MotorConfig()
        self.protection = ProtectionTable()
        one_euro = dict(min_cutoff=1.0, beta=0.03)
        remover = HOLD_SETTINGS.copy()
        if strong_filtering:
            one_euro.update(min_cutoff=0.6, beta=0.008)
            remover.update(q=0.55, move_speed=450.0, min_tremor=1.0,
                           hold_cutoff=1.5, hold_speed=160.0)
        self.one_euro = JointFilters(**one_euro)
        self.remover = JointRemovers(**remover)
        self.last: dict[int, tuple[int, int]] = {}   # motor id -> (raw, sent) leader position
        self.brain = _load_brain() if brain else None  # display only
        self.meters = {"leader": ShakeMeter(), "sent": ShakeMeter(), "follower": ShakeMeter()}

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
        self.meters["leader"].update({m: raw for m, (raw, _) in self.last.items() if m != GRIPPER_ID}, t)
        self.meters["sent"].update({m: sent for m, (_, sent) in self.last.items() if m != GRIPPER_ID}, t)
        self.meters["follower"].update({m: f.present_position for m, f in follower.items() if m != GRIPPER_ID}, t)
        if self.brain:
            try:
                self.brain.update({m: s.present_position for m, s in leader.items()}, t)
            except Exception as e:  # noqa: BLE001  (the display must never stop the arm)
                logger.warning("AI brain off: %s", e)
                self.brain = None
        return cmds

    def status(self) -> str:
        line = f"mode={self.mode:8} deadband={self.config.deadband}"
        if self.config.min_accel >= RESPONSIVE["min_accel"]:
            line += f" responsive(accel {self.config.min_accel})"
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
        lead, sent, fol = (self.meters[k].size() for k in ("leader", "sent", "follower"))
        line += f"\n    shake 4-8 Hz (steps): hand {lead:5.1f} -> sent {sent:5.1f} -> follower {fol:5.1f}"
        if lead > 2:
            line += f"   (sent = {100 * sent / lead:.0f}% of hand)"
        return line

    def live_state(self) -> dict:
        """What the live window shows: mode, AI brain, shake meter (steps)."""
        ai = None
        if self.brain:
            ai = {"state": self.brain.state, "confidence": self.brain.confidence,
                  "probs": dict(getattr(self.brain, "probs", {}))}
        return {
            "time": time.time(), "mode": self.mode,
            "deadband": self.config.deadband, "accel": self.config.min_accel,
            "ai": ai,
            "shake": {k: self.meters[m].size() for k, m in (("hand", "leader"), ("sent", "sent"), ("robot", "follower"))},
        }


def write_live(path: str, state: dict) -> None:
    """Replace the live file in one step, so the window never reads half a file."""
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(state, f)
    os.replace(tmp, path)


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


async def run(args) -> None:
    from commands import send_motor_commands, set_torque
    from main import BusReader, _Throttle, _wait_for_first_frame
    from state import find_bus, parse_motor_state, resolve_bus_serial
    from software.station.shared.station_py import new_station_client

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

    fast = dict(RESPONSIVE) if args.responsive or args.accel else {}
    if args.accel:
        fast["min_accel"] = args.accel      # small moves get this; big moves ease toward max_accel
    config = MotorConfig(deadband=args.deadband, **fast)
    teleop = TremorTeleop(args.mode, config, strong_filtering=args.strong_filtering)
    keys: asyncio.Queue = asyncio.Queue()

    log_file = open(args.log, "w", newline="") if args.log else None
    log = csv.writer(log_file) if log_file else None
    if log:
        log.writerow(["t", "mode", "motor", "leader", "sent", "follower"])

    print(__doc__.split("Usage")[0])
    await set_torque(client, follower_serial, motor_ids, enable=True)
    status = _Throttle(STATUS_INTERVAL_S)
    live = _Throttle(LIVE_INTERVAL_S)
    live_path = args.live
    stale = _Throttle()
    try:
        with _keyboard_input(keys):
            while True:
                tick_start = time.monotonic()
                while not keys.empty():
                    k = keys.get_nowait()
                    if k in MODES:
                        teleop.set_mode(MODES[k])
                        print(f">>> mode: {teleop.mode}")
                    elif k == "r":
                        teleop.relearn()
                        print(">>> tremor forgotten, re-learning")
                    elif k == "q":
                        return
                now = time.monotonic_ns()
                if now - leader.latest_stamp_ns > MAX_DATA_AGE_NS or now - follower.latest_stamp_ns > MAX_DATA_AGE_NS:
                    if stale.ready():
                        logger.warning("stale data from Station, skipping")
                else:
                    lbus = find_bus(leader.latest, leader_serial)
                    fbus = find_bus(follower.latest, follower_serial)
                    if lbus is not None and fbus is not None:
                        stamp = lbus.get_system_stamp_ns() or leader.latest_stamp_ns
                        t = stamp / 1e9
                        lstates = {m.get_id(): parse_motor_state(m) for m in (lbus.get_motors() or [])}
                        fstates = {m.get_id(): parse_motor_state(m) for m in (fbus.get_motors() or [])}
                        cmds = teleop.tick(lstates, fstates, t)
                        if cmds:
                            await send_motor_commands(client, follower_serial, cmds)
                        if log:
                            for mid, (raw, sent) in teleop.last.items():
                                fs = fstates.get(mid)
                                log.writerow([f"{t:.4f}", teleop.mode, mid, raw, sent, fs.present_position if fs else ""])
                if status.ready():
                    print(teleop.status())
                if live_path and live.ready():
                    try:
                        write_live(live_path, teleop.live_state())
                    except Exception as e:  # noqa: BLE001  (the window must never stop the arm)
                        logger.warning("live file off: %s", e)
                        live_path = None
                sleep = TELEOP_REFRESH_INTERVAL_S - (time.monotonic() - tick_start)
                await asyncio.sleep(max(0.0, sleep))
    finally:
        for task in tasks:
            task.cancel()
        if log_file:
            log_file.close()
        await set_torque(client, follower_serial, motor_ids, enable=False)
        print("Follower torque off.")


def _accel(text: str) -> int:
    v = int(text)
    if not 1 <= v <= 254:
        raise argparse.ArgumentTypeError("must be 1-254 (motor limit)")
    return v


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", default="localhost", help="Station address (both arms on one Station)")
    p.add_argument("--leader-bus", required=True, help="leader serial (record_arm.py --list)")
    p.add_argument("--follower-bus", required=True, help="follower serial")
    p.add_argument("--mode", default="raw", choices=list(MODES.values()), help="mode at start")
    p.add_argument("--strong-filtering", action="store_true", help="increase smoothing in One Euro and Remover")
    p.add_argument("--deadband", type=int, default=MotorConfig().deadband,
                   help="ignore leader moves smaller than this many steps (default 20)")
    p.add_argument("--log", help="CSV file to record leader / sent / follower positions")
    p.add_argument("--live", metavar="FILE", help="write the AI + shake meter here 10x/s for live_window.py")
    p.add_argument("--accel", type=_accel, metavar="1-254",
                   help="follower acceleration for small moves (implies --responsive, which uses 100; motor max 254)")
    p.add_argument("--responsive", action="store_true",
                   help="full acceleration for small moves too (stock teleop is sluggish there and hides the shake)")
    args = p.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        pass
    except (RuntimeError, TimeoutError) as e:
        print(f"FAIL: {e}")
        print("Check: Station running (--server), arms powered, bus serials from record_arm.py --list.")
        sys.exit(1)


if __name__ == "__main__":
    main()
