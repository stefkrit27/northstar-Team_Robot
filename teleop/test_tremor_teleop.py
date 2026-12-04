"""Tests for the tremor teleop logic (no arms, no Station needed).

Run from ~/hackathon-northstar/teleop:
    uv run --python 3.12 --no-project python test_tremor_teleop.py
"""

import json
import math
import os
import tempfile

from tremor_teleop import GRIPPER_ID, RESPONSIVE, TremorTeleop, write_live  # first: sets up import paths
from config import MotorConfig  # noqa: E402  (NormaCore teleop example)
from mirror import MotorState  # noqa: E402
from replay import replay  # noqa: E402

RATE = 50.0
FULL = dict(range_min=0, range_max=4095)


def shaky(seconds, amp=15.0, hz=5.5, base=2000):
    ts = [k / RATE for k in range(int(seconds * RATE))]
    return ts, [int(round(base + amp * math.sin(2 * math.pi * hz * t))) for t in ts]


def rms_dev(xs):
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def test_raw_mode_passes_position_through():
    tt = TremorTeleop("raw", MotorConfig(deadband=0, current_threshold=0))
    leader = {1: MotorState(present_position=3000, target_position=3000, **FULL)}
    follower = {1: MotorState(present_position=1000, target_position=1000, **FULL)}
    cmd = tt.tick(leader, follower, 0.0)[0]
    expected = 20 + int(3000 / 4095 * (4095 - 40))   # example maps through the calibrated arc
    assert cmd.goal == expected, (cmd.goal, expected)


def test_remover_calms_the_follower():
    ts, xs = shaky(8)
    raw = replay(ts, {1: xs}, "raw", deadband=0)[1]
    rem = replay(ts, {1: xs}, "remover", deadband=0)[1]
    tail = slice(int(4 * RATE), None)
    ratio = rms_dev(rem[tail]) / rms_dev(raw[tail])
    print(f"  follower shake with remover: {100 * ratio:.0f}% of raw")
    assert ratio < 0.2


def test_filters_stay_warm_across_mode_switch():
    ts, xs = shaky(8)
    tt = TremorTeleop("raw")
    outs = []
    for k, (t, x) in enumerate(zip(ts, xs)):
        if k == int(5 * RATE):
            tt.set_mode("remover")
        outs.append(tt.filtered_position(1, x, t))
    right_after = outs[int(5 * RATE):int(5.5 * RATE)]
    print(f"  shake in the first 0.5 s after switching to remover: {rms_dev(right_after):.1f} steps (raw ~{15 / math.sqrt(2):.1f})")
    assert rms_dev(right_after) < 3


def test_relearn_forgets_the_tremor():
    ts, xs = shaky(4)
    tt = TremorTeleop("remover")
    for t, x in zip(ts, xs):
        tt.filtered_position(1, x, t)
    assert tt.remover.status(1)[0] is not None
    tt.relearn()
    assert tt.remover.status(1) == (None, 0.0, 0.0)


def test_gripper_and_unreported_motors_untouched():
    ts, xs = shaky(4)
    tt = TremorTeleop("remover")
    for t, x in zip(ts, xs):
        assert tt.filtered_position(GRIPPER_ID, x, t) == x
    assert tt.filtered_position(2, 0, 5.0) == 0


def test_status_reports_tremor():
    ts, xs = shaky(4)
    tt = TremorTeleop("remover")
    for t, x in zip(ts, xs):
        tt.tick({3: MotorState(present_position=x, target_position=x, **FULL)}, {}, t)
    s = tt.status()
    print(f"  {s}")
    assert "m3: 5.5 Hz" in s


def test_ai_brain_shows_what_the_hand_does():
    ts, xs = shaky(4, amp=10)
    tt = TremorTeleop("remover")
    assert "AI sees: learning..." in tt.status()
    for t, x in zip(ts, xs):
        leader = {m: MotorState(present_position=x if 2 <= m <= 5 else 2000, target_position=x, **FULL)
                  for m in range(1, 9)}
        tt.tick(leader, {}, t)
    s = tt.status()
    print(f"  {s}")
    assert "AI sees: shaking" in s


def test_ai_brain_error_never_stops_the_arm():
    class Broken:
        def update(self, *_):
            raise RuntimeError("boom")

    tt = TremorTeleop("raw", MotorConfig(deadband=0, current_threshold=0))
    tt.brain = Broken()
    leader = {1: MotorState(present_position=3000, target_position=3000, **FULL)}
    follower = {1: MotorState(present_position=1000, target_position=1000, **FULL)}
    assert len(tt.tick(leader, follower, 0.0)) == 1      # command still sent
    assert tt.brain is None and "AI sees" not in tt.status()


def test_responsive_gives_small_moves_full_acceleration():
    leader = {1: MotorState(present_position=2030, target_position=2030, **FULL)}
    follower = {1: MotorState(present_position=2000, target_position=2000, **FULL)}
    stock = TremorTeleop("raw", MotorConfig(deadband=8, current_threshold=0)).tick(leader, follower, 0.0)[0]
    fast_cfg = MotorConfig(deadband=8, current_threshold=0, **RESPONSIVE)
    fast_tt = TremorTeleop("raw", fast_cfg)
    fast = fast_tt.tick(leader, follower, 0.0)[0]
    print(f"  30-step move: stock accel {stock.accel}, speed {stock.speed} | responsive accel {fast.accel}, speed {fast.speed}")
    assert stock.accel < 10 and fast.accel >= 100 and fast.speed >= 1500
    assert "responsive" in fast_tt.status()
    max_tt = TremorTeleop("raw", MotorConfig(deadband=8, current_threshold=0, **{**RESPONSIVE, "min_accel": 254}))
    assert max_tt.tick(leader, follower, 0.0)[0].accel >= 250   # eases toward 100 for big moves
    assert "accel 254" in max_tt.status()


def run_with_follower(mode, seconds=8):
    """Shaky leader on joint 3; the follower reaches each sent position one tick later."""
    ts, xs = shaky(seconds, amp=15)
    tt = TremorTeleop(mode, MotorConfig(deadband=0, current_threshold=0), brain=False)
    fpos = xs[0]
    for t, x in zip(ts, xs):
        tt.tick({3: MotorState(present_position=x, target_position=x, **FULL)},
                {3: MotorState(present_position=fpos, target_position=fpos, **FULL)}, t)
        fpos = tt.last[3][1]
    return tt


def test_shake_meter_shows_where_shake_goes():
    raw, rem = run_with_follower("raw"), run_with_follower("remover")
    size = lambda tt, k: tt.meters[k].size()
    print(f"  raw:     hand {size(raw, 'leader'):.1f} -> sent {size(raw, 'sent'):.1f} -> follower {size(raw, 'follower'):.1f}")
    print(f"  remover: hand {size(rem, 'leader'):.1f} -> sent {size(rem, 'sent'):.1f} -> follower {size(rem, 'follower'):.1f}")
    true_rms = 15 / math.sqrt(2)
    assert abs(size(raw, "leader") - true_rms) < 1.5          # meter reads the real shake size
    assert abs(size(raw, "sent") - size(raw, "leader")) < 0.5 # raw sends it all
    assert size(rem, "sent") < 0.2 * size(rem, "leader")      # remover sends little
    assert size(rem, "follower") < 0.2 * size(raw, "follower")
    assert "hand" in rem.status() and "% of hand" in rem.status()


def test_live_state_for_the_window():
    ts, xs = shaky(4, amp=10)
    tt = TremorTeleop("remover")
    for t, x in zip(ts, xs):
        leader = {m: MotorState(present_position=x if 2 <= m <= 5 else 2000, target_position=x, **FULL)
                  for m in range(1, 9)}
        tt.tick(leader, {}, t)
    s = tt.live_state()
    print(f"  {s['mode']} | AI {s['ai']['state']} {100 * s['ai']['confidence']:.0f}% | hand {s['shake']['hand']:.1f} sent {s['shake']['sent']:.1f}")
    assert s["mode"] == "remover" and s["ai"]["state"] == "shaking"
    assert abs(sum(s["ai"]["probs"].values()) - 1) < 1e-6
    assert s["shake"]["sent"] < 0.5 * s["shake"]["hand"]
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "live.json")
        write_live(path, s)
        write_live(path, s)                                   # replacing works too
        assert json.load(open(path)) == json.loads(json.dumps(s))
        assert os.listdir(d) == ["live.json"]                 # no temp file left behind
    no_brain = TremorTeleop("raw", brain=False).live_state()
    assert no_brain["ai"] is None and json.dumps(no_brain)


def test_bad_mode():
    try:
        TremorTeleop("turbo")
    except ValueError:
        return
    raise AssertionError("accepted a bad mode")


if __name__ == "__main__":
    tests = [v for k, v in globals().items() if k.startswith("test_")]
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
