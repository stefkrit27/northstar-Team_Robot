"""Tests for record_arm.py using fake Station frames (no arms needed).

Run from ~/hackathon-northstar/tools:
    uv run --python 3.12 --no-project python test_record_arm.py
"""

import csv
import struct
import tempfile
from pathlib import Path

from record_arm import PRESENT_POSITION_ADDR, Recorder, list_buses, read_bus, st3215


def motor_state(position: int) -> bytes:
    state = bytearray(0x50)
    struct.pack_into("<H", state, PRESENT_POSITION_ADDR, position)
    return bytes(state)


def frame(stamp_ns: int, buses: dict[str, dict[int, int]]) -> bytes:
    return st3215.InferenceState(buses=[
        st3215.InferenceState_BusState(
            bus=st3215.ST3215Bus(serial_number=serial, port_name=f"/dev/{serial}"),
            system_stamp_ns=stamp_ns,
            motors=[st3215.InferenceState_MotorState(id=i, state=motor_state(p), range_min=0, range_max=4095)
                    for i, p in motors.items()],
        ) for serial, motors in buses.items()
    ]).encode()


LEADER, FOLLOWER = "LEAD123", "FOLL456"


def test_list_buses():
    f = frame(1, {LEADER: {1: 100, 2: 200}, FOLLOWER: {1: 300}})
    assert list_buses(f) == [(LEADER, f"/dev/{LEADER}", 2), (FOLLOWER, f"/dev/{FOLLOWER}", 1)]


def test_read_bus_picks_the_right_arm():
    f = frame(5_000, {LEADER: {1: 100, 2: 200}, FOLLOWER: {1: 300}})
    assert read_bus(f, LEADER) == (5_000, {1: 100, 2: 200})
    assert read_bus(f, FOLLOWER) == (5_000, {1: 300})
    assert read_bus(f, "NOPE") is None


def test_negative_encoder_flag_is_normalised():
    f = frame(1, {LEADER: {1: 0x8000 | 10}})
    assert read_bus(f, LEADER) == (1, {1: 4086})


def test_recorder_skips_repeats_and_early_frames():
    rec = Recorder(LEADER)
    assert not rec.add(frame(50, {LEADER: {1: 1}}), not_before_ns=100)   # before GO
    assert rec.add(frame(100, {LEADER: {1: 2}}), not_before_ns=100)
    assert not rec.add(frame(100, {LEADER: {1: 3}}), not_before_ns=100)  # same stamp
    assert not rec.add(frame(150, {FOLLOWER: {1: 9}}), not_before_ns=100)  # other arm only
    assert rec.add(frame(150, {LEADER: {1: 4}}), not_before_ns=100)
    assert [p for _, p in rec.rows] == [{1: 2}, {1: 4}]


def test_csv_output():
    rec = Recorder(LEADER)
    for k in range(20):
        rec.add(frame(1_000_000_000 + k * 50_000_000, {LEADER: {1: 2000 + k, 2: 1000}}))
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "sub" / "r.csv"
        rec.write_csv(path)
        rows = list(csv.reader(open(path)))
    assert rows[0] == ["t", "m1", "m2"]
    assert rows[1] == ["0.0000", "2000", "1000"]
    assert rows[20] == ["0.9500", "2019", "1000"]
    s = rec.summary()
    print(s)
    assert "20 samples" in s and "m1: moved 19 steps" in s


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {test.__name__} {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
