"""Tests for the live window (no arms, no screen needed).

Run from ~/hackathon-northstar/teleop:
    uv run --python 3.12 --no-project --with matplotlib python test_live_window.py
"""

import json
import math
import os
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from tremor_teleop import TremorTeleop, write_live  # noqa: E402  (sets up import paths)
from mirror import MotorState  # noqa: E402
from live_window import Demo, LiveView, make_server, read_state  # noqa: E402

FULL = dict(range_min=0, range_max=4095)


def teleop_states(mode, seconds=6.0, switch_to=None, switch_at=None):
    """Live states from the real teleop logic: shaky hand on joints 2-5, follower copies what we send."""
    tt = TremorTeleop(mode)
    states, fpos = [], {}
    for k in range(int(seconds * 50)):
        t = k / 50
        if switch_to and t >= switch_at:
            tt.set_mode(switch_to)
        x = int(round(2000 + 12 * math.sin(2 * math.pi * 5.5 * t)))
        leader = {m: MotorState(present_position=x if 2 <= m <= 5 else 2000, target_position=x, **FULL)
                  for m in range(1, 8)}
        follower = {m: MotorState(present_position=fpos.get(m, 2000), target_position=2000, **FULL)
                    for m in range(1, 8)}
        tt.tick(leader, follower, t)
        fpos = {m: sent for m, (_, sent) in tt.last.items()}
        if k % 5 == 0:
            s = tt.live_state()
            s["time"] = t
            states.append(s)
    return states


def render(states, now=None):
    fig = plt.figure(figsize=(12.8, 7.2), dpi=50)
    view = LiveView(fig)
    for s in states:
        view.add(s)
    view.draw(states[-1]["time"] if now is None else now)
    fig.canvas.draw()
    plt.close(fig)
    return view


def test_remover_from_real_teleop_output():
    view = render(teleop_states("remover"))
    print(f"  mode {view.mode_text.get_text()} | AI {view.ai_text.get_text()} | {view.big.get_text()} {view.big_sub.get_text()!r}")
    assert view.mode_text.get_text() == "TRELESS"
    assert view.ai_text.get_text() == "TREMOR" and "% sure" in view.ai_conf.get_text()
    assert view.big.get_text().startswith("−") and int(view.big.get_text()[1:-1]) >= 70
    assert not view.waiting.get_visible()


def test_raw_sends_everything():
    view = render(teleop_states("raw"))
    print(f"  mode {view.mode_text.get_text()} | {view.big.get_text()}")
    assert view.mode_text.get_text() == "RAW" and view.big.get_text() == "100%"


def test_timeline_shows_the_switch():
    view = render(teleop_states("raw", seconds=10, switch_to="remover", switch_at=5))
    modes = view.mode_band.get_array()[0]
    assert 0 in modes and 2 in modes                       # raw band, then remover band
    assert list(modes).index(2) > list(modes).index(0)


def test_waiting_when_teleop_stops():
    states = teleop_states("remover", seconds=3)
    assert render(states, now=states[-1]["time"] + 5).waiting.get_visible()
    fig = plt.figure(); view = LiveView(fig); view.draw(time.time()); plt.close(fig)
    assert view.waiting.get_visible()                       # no data at all


def test_ai_off_and_learning():
    s = teleop_states("raw", seconds=1)[-1]
    assert render([s]).ai_text.get_text() == "LEARNING…"
    s = dict(s, ai=None)
    assert render([s]).ai_text.get_text() == "AI OFF"


def test_reads_the_file_teleop_writes():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "live.json")
        assert read_state(Path(path)) is None        # not there yet
        write_live(path, teleop_states("remover", seconds=3)[-1])
        s = read_state(Path(path))
        assert s["mode"] == "remover" and "hand" in s["shake"]
        open(path, "w").write("{half")
        assert read_state(Path(path)) is None        # broken file: skip, no crash


def test_demo_data_is_marked():
    fig = plt.figure(); view = LiveView(fig, demo=True)
    demo = Demo()
    for k in range(200):
        view.add(demo.state(k / 10))
    view.draw(19.9)
    texts = [t.get_text() for t in fig.texts]
    plt.close(fig)
    assert "DEMO DATA (no arm)" in texts
    assert all(abs(sum(demo.state(t)["ai"]["probs"].values()) - 1) < 1e-9
               for t in (5, 10, 20) if demo.state(t)["ai"]["probs"])


def test_browser_server():
    import threading
    import urllib.request
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "live.json"
        server = make_server(path, port=0)                        # port 0: any free port
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            page = urllib.request.urlopen(base + "/").read().decode()
            assert "Treless" in page and "live.json" in page
            d0 = json.loads(urllib.request.urlopen(base + "/live.json").read())
            assert d0["state"] is None and not d0["demo"]         # teleop not running yet
            write_live(str(path), teleop_states("remover", seconds=3)[-1])
            d1 = json.loads(urllib.request.urlopen(base + "/live.json").read())
            assert d1["state"]["mode"] == "remover" and abs(d1["now"] - time.time()) < 5
        finally:
            server.shutdown(); server.server_close()
    demo = make_server(Path("nothing.json"), port=0, demo=True)
    threading.Thread(target=demo.serve_forever, daemon=True).start()
    try:
        d2 = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{demo.server_address[1]}/live.json").read())
        assert d2["demo"] and d2["state"]["shake"]["hand"] > 0 and abs(d2["state"]["time"] - time.time()) < 5
    finally:
        demo.shutdown(); demo.server_close()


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
