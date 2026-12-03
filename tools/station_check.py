"""Read-only Station health check.

Connects to a NormaCore Station, follows a few queues for a few seconds and
reports what arrived. For every ST3215 bus it lists the motors with their
present position and calibrated range. It never sends commands, so it is safe
to run with the arms plugged in.

Usage (from ~/hackathon-northstar/tools):
    uv run --python 3.12 --no-project python station_check.py
    uv run --python 3.12 --no-project python station_check.py --server 192.168.1.20 --seconds 10
"""

import argparse
import asyncio
import logging
import struct
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent / "norma-core"
sys.path.insert(0, str(REPO / "software" / "station" / "shared"))
sys.path.insert(0, str(REPO))

from station_py import new_station_client  # noqa: E402
from target.gen_python.protobuf.drivers.st3215 import st3215  # noqa: E402

ST3215_QUEUE = "st3215/inference"
DEFAULT_QUEUES = [ST3215_QUEUE, "system/rx"]

PRESENT_POSITION_ADDR = 0x38
MAX_ANGLE_STEP = 4095
SIGN_BIT_MASK = 0x8000


def present_position(state: bytes) -> int | None:
    if len(state) < PRESENT_POSITION_ADDR + 2:
        return None
    raw = struct.unpack_from("<H", state, PRESENT_POSITION_ADDR)[0]
    if raw & SIGN_BIT_MASK:
        return (MAX_ANGLE_STEP + 1 - (raw & MAX_ANGLE_STEP)) & MAX_ANGLE_STEP
    return raw & MAX_ANGLE_STEP


def describe_buses(frame: bytes) -> list[str]:
    reader = st3215.InferenceStateReader(memoryview(frame))
    lines = []
    for bus_state in reader.get_buses() or []:
        bus = bus_state.get_bus()
        name = f"{bus.get_port_name()} (serial {bus.get_serial_number()})" if bus else "unknown bus"
        motors = bus_state.get_motors() or []
        lines.append(f"  Bus {name}: {len(motors)} motors")
        for motor in motors:
            pos = present_position(bytes(motor.get_state() or b""))
            lines.append(
                f"    motor {motor.get_id():2d}: position={pos}, "
                f"range=[{motor.get_range_min()}, {motor.get_range_max()}]"
            )
    return lines


async def check(server: str, seconds: float, queues: list[str]) -> int:
    logging.basicConfig(level=logging.WARNING)
    log = logging.getLogger("station_check")

    try:
        client = await new_station_client(server, log)
    except TimeoutError:
        print(f"FAIL: could not connect to Station at {server} (is `station --tcp` running?)")
        return 1
    print(f"Connected to Station at {client.addr}")

    counts = {q: 0 for q in queues}
    errors: dict[str, object] = {}
    latest_st3215: bytes | None = None

    async def drain(queue_id: str) -> None:
        nonlocal latest_st3215
        target: asyncio.Queue = asyncio.Queue()
        error_queue = client.follow(queue_id, target)
        while True:
            get_entry = asyncio.ensure_future(target.get())
            get_error = asyncio.ensure_future(error_queue.get())
            done, pending = await asyncio.wait({get_entry, get_error}, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            if get_error in done:
                errors[queue_id] = get_error.result()
                return
            entry = get_entry.result()
            if entry is None:
                return
            counts[queue_id] += 1
            if queue_id == ST3215_QUEUE:
                latest_st3215 = bytes(entry.Data)

    tasks = [asyncio.create_task(drain(q)) for q in queues]
    await asyncio.sleep(seconds)
    for task in tasks:
        task.cancel()

    print(f"\nQueues over {seconds:g}s:")
    for q in queues:
        status = f"error: {errors[q]!r}" if q in errors else f"{counts[q]} entries ({counts[q] / seconds:.1f}/s)"
        print(f"  {q:20s} {status}")

    print("\nST3215 buses:")
    bus_lines = describe_buses(latest_st3215) if latest_st3215 else []
    if bus_lines:
        print("\n".join(bus_lines))
    else:
        print("  none found (expected when no arm is plugged in)")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", default="localhost", help="Station host, optionally host:port (default port 8888)")
    parser.add_argument("--seconds", type=float, default=5.0, help="How long to listen")
    parser.add_argument("--queue", action="append", dest="queues", help="Queue to follow (repeatable)")
    args = parser.parse_args()
    sys.exit(asyncio.run(check(args.server, args.seconds, args.queues or DEFAULT_QUEUES)))


if __name__ == "__main__":
    main()
