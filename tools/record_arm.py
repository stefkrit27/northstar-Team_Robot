"""Record one arm's motor positions from a Station to CSV. Read-only: never sends commands.

Step 5 of the plan: real leader-arm recordings for the tremor remover and the AI brain.

Usage (from ~/hackathon-northstar/tools):
    # 1. Which buses (arms) does Station see?
    uv run --python 3.12 --no-project python record_arm.py --list

    # 2. Record 60 s of the leader arm under a label
    uv run --python 3.12 --no-project python record_arm.py --bus <LEADER_SERIAL> --label hold_steady --who sk

Files land in ~/hackathon-northstar/recordings/, named <time>_<label>_<who>.csv.
Columns: t (seconds since start, Station's own timestamps), m<id> (encoder position 0-4095).
"""

import argparse
import asyncio
import csv
import logging
import struct
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT / "norma-core"
sys.path.insert(0, str(REPO / "software" / "station" / "shared"))
sys.path.insert(0, str(REPO))

from target.gen_python.protobuf.drivers.st3215 import st3215  # noqa: E402

QUEUE = "st3215/inference"
RECORDINGS = ROOT / "recordings"
PRESENT_POSITION_ADDR = 0x38
MAX_ANGLE_STEP = 4095
SIGN_BIT_MASK = 0x8000

LABELS = {
    "hold_steady": "hold the arm still, no shaking",
    "move_steady": "slow natural moves (reach, pour, draw), no shaking",
    "reach_fast": "quick reaches, no shaking",
    "hold_shake": "hold still while imitating a tremor",
    "move_shake": "slow moves while imitating a tremor",
    "irregular": "slow irregular jerky movements (dyskinesia-like)",
    "mixed": "free mix: holds, moves, shaking on and off",
}


def present_position(state: bytes) -> int | None:
    if len(state) < PRESENT_POSITION_ADDR + 2:
        return None
    raw = struct.unpack_from("<H", state, PRESENT_POSITION_ADDR)[0]
    if raw & SIGN_BIT_MASK:
        return (MAX_ANGLE_STEP + 1 - (raw & MAX_ANGLE_STEP)) & MAX_ANGLE_STEP
    return raw & MAX_ANGLE_STEP


def list_buses(frame: bytes) -> list[tuple[str, str, int]]:
    """(serial, port, motor count) for every bus in an inference frame."""
    reader = st3215.InferenceStateReader(memoryview(frame))
    out = []
    for bus_state in reader.get_buses() or []:
        bus = bus_state.get_bus()
        if bus is None:
            continue
        out.append((bus.get_serial_number() or "", bus.get_port_name() or "",
                    len(bus_state.get_motors() or [])))
    return out


def read_bus(frame: bytes, serial: str) -> tuple[int, dict[int, int]] | None:
    """(Station timestamp ns, {motor id: position}) for one bus, or None if absent."""
    reader = st3215.InferenceStateReader(memoryview(frame))
    for bus_state in reader.get_buses() or []:
        bus = bus_state.get_bus()
        if bus is None or (bus.get_serial_number() or "") != serial:
            continue
        positions = {}
        for motor in bus_state.get_motors() or []:
            pos = present_position(bytes(motor.get_state() or b""))
            if pos is not None:
                positions[motor.get_id()] = pos
        return bus_state.get_system_stamp_ns(), positions
    return None


class Recorder:
    """Collects frames for one bus into rows; skips repeated frames."""

    def __init__(self, serial: str):
        self.serial = serial
        self.rows: list[tuple[int, dict[int, int]]] = []
        self.motor_ids: list[int] = []
        self._last_stamp = None

    def add(self, frame: bytes, not_before_ns: int = 0) -> bool:
        got = read_bus(frame, self.serial)
        if got is None:
            return False
        stamp, positions = got
        if stamp < not_before_ns or stamp == self._last_stamp or not positions:
            return False
        self._last_stamp = stamp
        if not self.motor_ids:
            self.motor_ids = sorted(positions)
        self.rows.append((stamp, positions))
        return True

    def write_csv(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        t0 = self.rows[0][0]
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t"] + [f"m{i}" for i in self.motor_ids])
            for stamp, pos in self.rows:
                w.writerow([f"{(stamp - t0) / 1e9:.4f}"] + [pos.get(i, "") for i in self.motor_ids])

    def summary(self) -> str:
        if len(self.rows) < 2:
            return f"{len(self.rows)} samples (too few)"
        stamps = [s for s, _ in self.rows]
        dur = (stamps[-1] - stamps[0]) / 1e9
        gaps = [(b - a) / 1e6 for a, b in zip(stamps, stamps[1:])]
        lines = [f"{len(self.rows)} samples over {dur:.1f}s = {len(self.rows) / dur:.1f} Hz, "
                 f"max gap {max(gaps):.0f} ms"]
        for i in self.motor_ids:
            vals = [p[i] for _, p in self.rows if i in p]
            lines.append(f"  m{i}: moved {max(vals) - min(vals)} steps (min {min(vals)}, max {max(vals)})")
        return "\n".join(lines)


async def _connect(server: str):
    from station_py import new_station_client
    log = logging.getLogger("record_arm")
    try:
        return await new_station_client(server, log)
    except TimeoutError:
        print(f"FAIL: could not connect to Station at {server} (is `station --tcp` running?)")
        return None


async def _first_frame(queue: asyncio.Queue, timeout: float) -> bytes | None:
    try:
        entry = await asyncio.wait_for(queue.get(), timeout)
    except asyncio.TimeoutError:
        return None
    return bytes(entry.Data) if entry is not None else None


async def do_list(server: str) -> int:
    client = await _connect(server)
    if client is None:
        return 1
    q: asyncio.Queue = asyncio.Queue()
    client.follow(QUEUE, q)
    frame = await _first_frame(q, 3.0)
    buses = list_buses(frame) if frame else []
    if not buses:
        print("No arms found on Station (no ST3215 buses). Check USB cables and power.")
        return 1
    print("Arms on Station (move one arm and run again with --bus to see which is which):")
    for serial, port, n in buses:
        print(f"  --bus {serial}   ({port}, {n} motors)")
    return 0


async def do_record(server: str, serial: str, label: str, who: str, seconds: float, countdown: int) -> int:
    client = await _connect(server)
    if client is None:
        return 1
    q: asyncio.Queue = asyncio.Queue()
    errors = client.follow(QUEUE, q)
    frame = await _first_frame(q, 3.0)
    if frame is None or read_bus(frame, serial) is None:
        found = [s for s, _, _ in list_buses(frame)] if frame else []
        print(f"FAIL: bus {serial} not on Station. Found: {found or 'none'}. Run with --list.")
        return 1

    print(f"Label '{label}': {LABELS.get(label, 'custom')}")
    for n in range(countdown, 0, -1):
        print(f"  starting in {n}...")
        await asyncio.sleep(1)
    print(f"  GO! recording {seconds:.0f}s")
    start_ns = time.time_ns()
    rec = Recorder(serial)
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not errors.empty():
            print(f"FAIL: stream error {errors.get_nowait()!r}")
            return 1
        try:
            entry = await asyncio.wait_for(q.get(), 0.5)
        except asyncio.TimeoutError:
            continue
        if entry is not None:
            rec.add(bytes(entry.Data), not_before_ns=start_ns)
    print("  STOP")

    if len(rec.rows) < 10:
        print(f"FAIL: only {len(rec.rows)} samples recorded; nothing saved.")
        return 1
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = RECORDINGS / f"{stamp}_{label}_{who}.csv"
    rec.write_csv(path)
    print(rec.summary())
    print(f"saved {path}")
    return 0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", default="localhost", help="Station host, optionally host:port")
    p.add_argument("--list", action="store_true", help="list arms (buses) on Station and exit")
    p.add_argument("--bus", help="serial of the arm to record (from --list)")
    p.add_argument("--label", default="mixed", help=f"what is recorded: {', '.join(LABELS)}")
    p.add_argument("--who", default="anon", help="initials of the person moving the arm")
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--countdown", type=int, default=3)
    a = p.parse_args()
    logging.basicConfig(level=logging.WARNING)
    if a.list:
        sys.exit(asyncio.run(do_list(a.server)))
    if not a.bus:
        p.error("--bus is required (find it with --list)")
    sys.exit(asyncio.run(do_record(a.server, a.bus, a.label, a.who, a.seconds, a.countdown)))


if __name__ == "__main__":
    main()
