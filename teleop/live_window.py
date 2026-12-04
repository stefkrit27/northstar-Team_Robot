"""Treless live view for the demo: what the robot gets, what the AI sees, where the shake goes.

A separate program next to tremor_teleop.py, so it can never stop or slow the arm.
Teleop writes a small file 10x per second; this shows it in the browser (any laptop,
nothing to install) at http://localhost:8765.

From ~/hackathon-northstar/teleop, terminal 1 (arm):
    uv run --python 3.12 --no-project python tremor_teleop.py --leader-bus ... --follower-bus ... --live live.json
terminal 2 (view):
    uv run --python 3.12 --no-project python live_window.py live.json

--demo shows made-up data (practise the pitch without arms; the page says DEMO DATA).
--window opens a matplotlib window instead of the browser (needs --with matplotlib and a GUI).
--snapshot out.png renders one matplotlib frame to a file.
"""

import argparse
import json
import math
import time
import webbrowser
from collections import deque
from pathlib import Path

PAGE = Path(__file__).resolve().with_name("live_page.html")
DEG = 360 / 4096          # encoder steps -> degrees
HISTORY_S = 30.0          # timeline length
STALE_S = 2.0             # no update for this long -> "waiting for teleop"
MIN_HAND = 5.0            # steps (~0.4°); below this there is no shake to compare
BINS = 300                # timeline resolution (0.1 s)

RAW, ONE, REM = "#f47230", "#7a7a7a", "#257de0"
HAND, INK, INK2, GRID, BG = "#9c9c9c", "#191919", "#666666", "#e6e6e6", "#ffffff"
MODES = {  # mode -> (pill text, colour)
    "raw": ("RAW", RAW),
    "one_euro": ("ONE EURO", ONE),
    "remover": ("TRELESS", REM),
}
AI = {  # brain state -> (pill text, colour)
    "still": ("STILL", "#3a9e5f"),
    "moving": ("MOVING", "#4b5563"),
    "shaking": ("TREMOR", "#c62f2f"),
    "irregular": ("IRREGULAR", "#8e5bd0"),
}
MODE_CODES = list(MODES)            # timeline band index; len() = no data
AI_CODES = list(AI)


class LiveView:
    def __init__(self, fig, demo: bool = False):
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import FancyBboxPatch

        self.fig = fig
        self.history: deque = deque()
        fig.patch.set_facecolor(BG)
        fig.text(0.04, 0.945, "Treless · live", size=21, weight="bold", color=INK)
        self.settings = fig.text(0.96, 0.95, "", size=12, color=INK2, ha="right")
        if demo:
            fig.text(0.96, 0.915, "DEMO DATA (no arm)", size=12, weight="bold", color="#c62f2f", ha="right")

        # Mode: what the robot gets
        ax = fig.add_axes([0.04, 0.62, 0.42, 0.27]); ax.set_axis_off()
        ax.text(0, 0.95, "THE ROBOT GETS", size=12, color=INK2, transform=ax.transAxes)
        self.mode_pill = FancyBboxPatch((0, 0.2), 1, 0.6, boxstyle="round,pad=0,rounding_size=0.08",
                                        transform=ax.transAxes, linewidth=0, facecolor=ONE)
        ax.add_patch(self.mode_pill)
        self.mode_text = ax.text(0.5, 0.5, "", size=31, weight="bold", color="white",
                                 ha="center", va="center", transform=ax.transAxes)
        ax.text(0, 0.02, "keys (in the teleop terminal): 1 raw · 2 one euro · 3 Treless", size=12, color=INK2, transform=ax.transAxes)

        # AI: what the classifier sees in the hand
        ax = fig.add_axes([0.53, 0.62, 0.43, 0.27]); ax.set_axis_off()
        ax.text(0, 0.95, "AI SEES (live classifier on your hand)", size=12, color=INK2, transform=ax.transAxes)
        self.ai_pill = FancyBboxPatch((0, 0.2), 0.52, 0.6, boxstyle="round,pad=0,rounding_size=0.08",
                                      transform=ax.transAxes, linewidth=0, facecolor=ONE)
        ax.add_patch(self.ai_pill)
        self.ai_text = ax.text(0.26, 0.5, "", size=30, weight="bold", color="white",
                               ha="center", va="center", transform=ax.transAxes)
        self.ai_conf = ax.text(0, 0.02, "", size=12, color=INK2, transform=ax.transAxes)
        self.probs_ax = fig.add_axes([0.53 + 0.43 * 0.68, 0.62 + 0.27 * 0.2, 0.43 * 0.25, 0.27 * 0.6])
        pa = self.probs_ax
        self.prob_bars = pa.barh(range(len(AI)), [0] * len(AI), height=0.62,
                                 color=[c for _, c in AI.values()])
        pa.set_yticks(range(len(AI)), [n.lower() for n, _ in AI.values()], size=11, color=INK2)
        pa.invert_yaxis(); pa.set_xlim(0, 1); pa.set_xticks([])
        for s in pa.spines.values():
            s.set_visible(False)
        pa.tick_params(left=False)
        self.prob_text = [pa.text(1.04, i, "", va="center", size=10, color=INK) for i in range(len(AI))]

        # Shake meter: hand -> sent -> robot
        fig.text(0.04, 0.555, "SHAKE 4–8 Hz (last second)", size=12, color=INK2)
        ax = self.shake_ax = fig.add_axes([0.14, 0.33, 0.50, 0.2])
        self.shake_bars = ax.barh(range(3), [0, 0, 0], height=0.62, color=[HAND, REM, REM])
        ax.set_yticks(range(3), ["Your hand", "Sent to robot", "Robot arm"], size=13, color=INK)
        ax.invert_yaxis(); ax.set_xticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(left=False)
        self.shake_text = [ax.text(0, i, "", va="center", size=13, color=INK) for i in range(3)]
        self.big = fig.text(0.815, 0.445, "", size=56, weight="bold", color=INK, ha="center", va="center")
        self.big_sub = fig.text(0.815, 0.35, "", size=14, color=INK2, ha="center", va="center")

        # Timeline: mode bands, hand vs sent, AI strip
        ax = self.time_ax = fig.add_axes([0.07, 0.115, 0.89, 0.15])
        mode_cmap = ListedColormap([RAW, ONE, REM, BG])
        self.mode_band = ax.imshow([[len(MODE_CODES)] * BINS], cmap=mode_cmap, vmin=-0.5, vmax=len(MODE_CODES) + 0.5,
                                   aspect="auto", alpha=0.16, extent=(-HISTORY_S, 0, 0, 1), interpolation="nearest")
        self.hand_line, = ax.plot([], [], color=HAND, lw=5, alpha=0.7, label="Your hand")
        self.sent_line, = ax.plot([], [], color=INK, lw=2, label="Sent to robot")
        ax.set_xlim(-HISTORY_S, 0)
        ax.set_xticks(range(-30, 1, 5), [f"{s} s" if s else "now" for s in range(-30, 1, 5)], size=10, color=INK2)
        ax.set_yticks([])
        ax.grid(axis="x", color=GRID, lw=0.8)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        from matplotlib.patches import Patch
        ax.legend(handles=[self.hand_line, self.sent_line, Patch(color=RAW, alpha=0.3, label="raw"),
                           Patch(color=REM, alpha=0.3, label="Treless")],
                  loc="upper left", bbox_to_anchor=(0, 1.32), ncol=4, frameon=False, fontsize=11)
        ai_ax = fig.add_axes([0.07, 0.035, 0.89, 0.028])
        ai_cmap = ListedColormap([c for _, c in AI.values()] + [BG])
        self.ai_band = ai_ax.imshow([[len(AI_CODES)] * BINS], cmap=ai_cmap, vmin=-0.5, vmax=len(AI_CODES) + 0.5,
                                    aspect="auto", extent=(-HISTORY_S, 0, 0, 1), interpolation="nearest")
        ai_ax.set_axis_off()
        fig.text(0.065, 0.049, "AI", size=11, color=INK2, ha="right", va="center")

        self.waiting = fig.text(0.5, 0.5, "Waiting for teleop…\nstart it with  --live live.json",
                                size=26, color=INK, ha="center", va="center", visible=False,
                                bbox=dict(boxstyle="round,pad=0.8", facecolor="white", edgecolor=GRID, alpha=0.95))

    def add(self, state: dict) -> None:
        if self.history and state["time"] <= self.history[-1]["time"]:
            return
        self.history.append(state)
        while self.history and state["time"] - self.history[0]["time"] > HISTORY_S + 1:
            self.history.popleft()

    def draw(self, now: float) -> None:
        last = self.history[-1] if self.history else None
        self.waiting.set_visible(last is None or now - last["time"] > STALE_S)
        if last is None:
            return
        mode_name, mode_col = MODES.get(last["mode"], (last["mode"].upper(), ONE))
        self.mode_text.set_text(mode_name)
        self.mode_pill.set_facecolor(mode_col)
        accel = last.get("accel")
        self.settings.set_text(f"deadband {last.get('deadband')} · accel {accel}" if accel else "")

        ai = last.get("ai")
        if not ai:
            self.ai_text.set_text("AI OFF"); self.ai_pill.set_facecolor(ONE); self.ai_conf.set_text("")
        elif ai.get("state") is None:
            self.ai_text.set_text("LEARNING…"); self.ai_pill.set_facecolor(ONE)
            self.ai_conf.set_text("needs 2 s of data")
        else:
            name, col = AI.get(ai["state"], (ai["state"].upper(), ONE))
            self.ai_text.set_text(name); self.ai_pill.set_facecolor(col)
            self.ai_conf.set_text(f"{100 * ai['confidence']:.0f}% sure · random forest, 8 motion features, 2 s window")
        self.ai_text.set_fontsize(30 if len(self.ai_text.get_text()) <= 7 else 23)
        probs = (ai or {}).get("probs") or {}
        for i, key in enumerate(AI_CODES):
            v = probs.get(key, 0.0)
            self.prob_bars[i].set_width(v)
            self.prob_text[i].set_text(f"{100 * v:.0f}%" if probs else "")

        shake = last["shake"]
        vals = [shake["hand"], shake["sent"], shake["robot"]]
        recent = [s["shake"]["hand"] for s in self.history if now - s["time"] <= 10]
        top = max(max(recent + vals) * 1.15, 0.5 / DEG)
        self.shake_ax.set_xlim(0, top * 1.18)
        for i, v in enumerate(vals):
            self.shake_bars[i].set_width(v)
            self.shake_text[i].set_text(f"{v * DEG:.1f}°")
            self.shake_text[i].set_x(v + top * 0.02)
        self.shake_bars[1].set_color(mode_col); self.shake_bars[2].set_color(mode_col)
        hand, sent = shake["hand"], shake["sent"]
        if hand <= MIN_HAND:
            self.big.set_text("–"); self.big_sub.set_text("shake your hand to see")
        elif last["mode"] == "raw":
            self.big.set_text(f"{100 * min(sent / hand, 1):.0f}%"); self.big_sub.set_text("of your shake goes\nto the robot")
        else:
            self.big.set_text(f"−{100 * max(1 - sent / hand, 0):.0f}%"); self.big_sub.set_text("of your shake kept\nfrom the robot")

        # Timeline: newest state at or before each 0.1 s bin
        hist = list(self.history)
        xs = [s["time"] - now for s in hist]
        self.hand_line.set_data(xs, [s["shake"]["hand"] * DEG for s in hist])
        self.sent_line.set_data(xs, [s["shake"]["sent"] * DEG for s in hist])
        ymax = max([s["shake"]["hand"] * DEG for s in hist] + [0.5]) * 1.15
        self.time_ax.set_ylim(0, ymax)
        self.mode_band.set_extent((-HISTORY_S, 0, 0, ymax))
        modes, ais, j = [], [], 0
        for b in range(BINS):
            tb = now - HISTORY_S + (b + 0.5) * HISTORY_S / BINS
            while j + 1 < len(hist) and hist[j + 1]["time"] <= tb:
                j += 1
            s = hist[j] if hist[j]["time"] <= tb and tb - hist[j]["time"] <= STALE_S else None
            modes.append(MODE_CODES.index(s["mode"]) if s and s["mode"] in MODES else len(MODE_CODES))
            st = (s.get("ai") or {}).get("state") if s else None
            ais.append(AI_CODES.index(st) if st in AI else len(AI_CODES))
        self.mode_band.set_data([modes])
        self.ai_band.set_data([ais])


class Demo:
    """Made-up teleop data: raw and remover take turns every 10 s, hand still at the start of each 30 s."""

    def state(self, t: float) -> dict:
        mode = "raw" if int(t // 10) % 2 == 0 else "remover"
        since = t % 10
        cycle = t % 30
        shaking = cycle > 3
        hand = 60 + 8 * math.sin(0.7 * t) if shaking else 2 + 0.5 * math.sin(3 * t)
        keep = 1.0 if mode == "raw" else max(0.13, 1 - 0.87 * since / 1.5)
        sent = hand * keep
        if cycle < 3:
            ai_state, probs = "still", {"still": 0.9, "moving": 0.06, "shaking": 0.02, "irregular": 0.02}
        elif cycle < 4.5:
            ai_state, probs = None, {}
        else:
            p = 0.84 + 0.06 * math.sin(1.3 * t)
            ai_state, probs = "shaking", {"still": 0.02, "moving": 0.06, "shaking": p, "irregular": 0.92 - p}
        return {"time": t, "mode": mode, "deadband": 8, "accel": 254,
                "ai": {"state": ai_state, "confidence": probs.get(ai_state, 0.0), "probs": probs},
                "shake": {"hand": hand, "sent": sent, "robot": 0.35 * sent + 1.5}}


def read_state(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def make_server(path: Path, port: int = 8765, demo: bool = False):
    """Local web server: the page, and /live.json = {now, state, demo} (state None if no file yet)."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    start, gen = time.time(), Demo()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route = self.path.split("?")[0]
            if route in ("/", "/index.html"):
                body, kind = PAGE.read_bytes(), "text/html; charset=utf-8"
            elif route == "/live.json":
                now = time.time()
                if demo:
                    state = gen.state(now - start)
                    state["time"] = now
                else:
                    state = read_state(path)
                body, kind = json.dumps({"now": now, "state": state, "demo": demo}).encode(), "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file", nargs="?", default="live.json", help="the file tremor_teleop.py --live writes")
    p.add_argument("--demo", action="store_true", help="made-up data, no arm needed")
    p.add_argument("--port", type=int, default=8765, help="browser view port (default 8765)")
    p.add_argument("--no-open", action="store_true", help="don't open the browser by itself")
    p.add_argument("--window", action="store_true", help="matplotlib window instead of the browser")
    p.add_argument("--snapshot", metavar="PNG", help="save one matplotlib frame to this file")
    p.add_argument("--at", type=float, default=25.0, help="--demo --snapshot: seconds of demo to show")
    a = p.parse_args()
    if not (a.window or a.snapshot):
        try:
            server = make_server(Path(a.file), a.port, a.demo)
        except OSError as e:
            raise SystemExit(f"port {a.port} busy ({e}); try --port 8766")
        url = f"http://localhost:{server.server_address[1]}/"
        print(f"Treless live view: {url}   (reading {a.file}; Ctrl+C to stop)")
        if not a.no_open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("stopped")
        return

    import matplotlib
    if a.snapshot:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    view = LiveView(fig, demo=a.demo)
    demo, path = Demo(), Path(a.file)

    if a.snapshot:
        if a.demo:
            for k in range(int(a.at * 10) + 1):
                view.add(demo.state(k / 10))
            view.draw(a.at)
        else:
            state = read_state(path)
            if state:
                view.add(state)
            view.draw(time.time())
        fig.savefig(a.snapshot, facecolor=BG)
        print(f"saved {a.snapshot}")
        return

    start = time.monotonic()

    def update(_):
        if a.demo:
            t = time.monotonic() - start
            view.add(demo.state(t)); view.draw(t)
        else:
            state = read_state(path)
            if state:
                view.add(state)
            view.draw(time.time())

    try:
        fig.canvas.manager.set_window_title("Treless - live")
    except AttributeError:
        pass
    anim = FuncAnimation(fig, update, interval=200, cache_frame_data=False)  # noqa: F841  (keep a reference)
    plt.show()


if __name__ == "__main__":
    main()
