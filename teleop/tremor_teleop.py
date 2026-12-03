"""Tremor-stabilized teleop: leader -> follower with a live mode switch (Step 4).

Same as NormaCore's st3215-remote-teleop example (reused for reading the arms,
safety and sending commands), plus a filter on the leader positions:

    1   raw        (no filter)
    2   one euro   (classic smoothing, our baseline)
    3   remover    (our tremor remover + hold smoothing)
    r   forget the learned tremor and re-learn it (demo: watch it lock on)
    q   quit (follower torque turns off: hold the arm or rest it first)

All filters run all the time, so switching modes never makes the arm jump.

Usage (from ~/hackathon-northstar/teleop):
    uv run --python 3.12 --no-project python tremor_teleop.py \\
        --server localhost --leader-bus <LEADER_SERIAL> --follower-bus <FOLLOWER_SERIAL>

Options: --arm so101 for an SO-101 pair, --mode remover, --deadband 8,
--log run.csv (records leader, filtered and follower positions).
"""

import argparse
import asyncio
import csv
import dataclasses
import logging
import os
import sys
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tremor"))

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
SO101_GRIPPER_ID = 6
STATUS_INTERVAL_S = 1.0


class TremorTeleop:
    """Pure teleop logic, no network: leader states in, follower commands out."""

    def __init__(
        self, mode: str = "remover", config: MotorConfig | None = None, *, gripper_id: int = GRIPPER_ID,
    ):
        if mode not in MODES.values():
            raise ValueError(f"mode must be one of {list(MODES.values())}")
        self.mode = mode
        self.config = config or MotorConfig()
        self.gripper_id = gripper_id
        self.protection = ProtectionTable()
        self.one_euro = JointFilters(min_cutoff=1.0, beta=0.03)
        self.remover = JointRemovers(**HOLD_SETTINGS)   # notch + hold smoothing
        self.last: dict[int, tuple[int, int]] = {}   # motor id -> (raw, sent) leader position

    def set_mode(self, mode: str) -> None:
        if mode not in MODES.values():
            raise ValueError(mode)
        self.mode = mode

    def relearn(self) -> None:
        self.remover.reset()

    def filtered_position(self, motor_id: int, position: int, t: float) -> int:
        """Run every filter (so they stay warm) and return the active mode's output."""
        if position == 0 or motor_id == self.gripper_id:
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
            applied = "active" if self.mode == "remover" else "standby"
            line += (f" | strongest tremor m{m}: {hz:.1f} Hz, size {size:.0f}, "
                     f"remover strength {100 * strength:.0f}% ({applied})")
        return line


def _read_keyboard_lines(loop: asyncio.AbstractEventLoop, queue: asyncio.Queue) -> None:
    """Keep accepting line-based commands when input is redirected."""
    for line in sys.stdin:
        if loop.is_closed():
            return
        loop.call_soon_threadsafe(queue.put_nowait, line.strip().lower())


@contextmanager
def _keyboard(queue: asyncio.Queue):
    """Read keys immediately on a Unix terminal and restore it on exit."""
    loop = asyncio.get_running_loop()
    if not sys.stdin.isatty() or os.name != "posix":
        threading.Thread(target=_read_keyboard_lines, args=(loop, queue), daemon=True).start()
        yield
        return

    import termios
    import tty

    fd = sys.stdin.fileno()
    settings = termios.tcgetattr(fd)

    def read_keys():
        data = os.read(fd, 32)
        if not data:
            loop.remove_reader(fd)
            return
        for line in data.decode("ascii", errors="ignore").splitlines():
            key = line.strip().lower()
            if key in MODES or key in ("r", "q"):
                queue.put_nowait(key)

    with ExitStack() as cleanup:
        cleanup.callback(termios.tcsetattr, fd, termios.TCSANOW, settings)
        tty.setcbreak(fd)
        loop.add_reader(fd, read_keys)
        cleanup.callback(loop.remove_reader, fd)
        yield


def _check_so101_bus(bus, serial: str) -> None:
    motors = (bus.get_motors() or []) if bus else []
    if {motor.get_id() for motor in motors} != set(range(1, SO101_GRIPPER_ID + 1)):
        raise RuntimeError(f"SO-101 bus {serial} must report motors 1–6 in Station")
    if any(not motor.get_range_freezed() or motor.get_range_min() == motor.get_range_max()
           for motor in motors):
        raise RuntimeError(f"SO-101 bus {serial} needs saved joint ranges in Station calibration")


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
    if leader_serial == follower_serial:
        raise RuntimeError("Use separate Station buses for the leader and follower")
    fbus = find_bus(follower.latest, follower_serial)
    motor_ids = [m.get_id() for m in (fbus.get_motors() or [])] if fbus else []
    if not motor_ids:
        raise RuntimeError(f"follower bus {follower_serial} has no motors")

    gripper_id = GRIPPER_ID
    if args.arm == "so101":
        _check_so101_bus(find_bus(leader.latest, leader_serial), leader_serial)
        _check_so101_bus(fbus, follower_serial)
        gripper_id = SO101_GRIPPER_ID
    config = MotorConfig(deadband=args.deadband)
    teleop = TremorTeleop(args.mode, config, gripper_id=gripper_id)
    keys: asyncio.Queue = asyncio.Queue()

    log_file = open(args.log, "w", newline="") if args.log else None
    log = csv.writer(log_file) if log_file else None
    if log:
        log.writerow(["t", "mode", "motor", "leader", "sent", "follower"])

    status = _Throttle(STATUS_INTERVAL_S)
    stale = _Throttle()
    keyboard = ExitStack()
    try:
        keyboard.enter_context(_keyboard(keys))
        print(__doc__.split("Usage")[0], flush=True)
        await set_torque(client, follower_serial, motor_ids, enable=True)
        while True:
            tick_start = time.monotonic()
            while not keys.empty():
                k = keys.get_nowait()
                if k in MODES:
                    teleop.set_mode(MODES[k])
                    print(f">>> mode: {teleop.mode}", flush=True)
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
                print(teleop.status(), flush=True)
            sleep = TELEOP_REFRESH_INTERVAL_S - (time.monotonic() - tick_start)
            await asyncio.sleep(max(0.0, sleep))
    finally:
        for task in tasks:
            task.cancel()
        try:
            await set_torque(client, follower_serial, motor_ids, enable=False)
        finally:
            keyboard.close()
            if log_file:
                log_file.close()
        print("Follower torque off.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", default="localhost", help="Station address (both arms on one Station)")
    p.add_argument("--leader-bus", required=True, help="leader serial (record_arm.py --list)")
    p.add_argument("--follower-bus", required=True, help="follower serial")
    p.add_argument("--arm", choices=("elrobot", "so101"), default="elrobot", help="arm model of both buses")
    p.add_argument("--mode", default="raw", choices=list(MODES.values()), help="mode at start")
    p.add_argument("--deadband", type=int, default=MotorConfig().deadband,
                   help="skip follower goal changes within this many encoder steps (default 20)")
    p.add_argument("--log", help="CSV file to record leader / sent / follower positions")
    args = p.parse_args()
    if args.deadband < 0:
        p.error("--deadband must be non-negative")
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
