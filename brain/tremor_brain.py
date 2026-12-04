"""AI brain, live: says what the hand is doing (still / moving / shaking / irregular).

Display only: it never changes what the arm does. Runs the random forest trained by
train_brain.py (brain_model.json) with the standard library only.

    brain = TremorBrain()
    brain.update({1: pos1, ..., 7: pos7}, t)   # every teleop tick, leader positions
    brain.state, brain.confidence              # e.g. "shaking", 0.93 (None until 2 s seen)
"""

import json
from array import array
from collections import deque
from pathlib import Path

from features import RATE_HZ, WINDOW, window_features

MODEL = Path(__file__).resolve().parent / "brain_model.json"
PERIOD = 1.0 / RATE_HZ      # the model was trained on 50 Hz samples
EARLY = 0.25 * PERIOD       # a sample may come this much early (timing jitter)
LABELS = {"still": "still", "moving": "moving", "shaking": "shaking (tremor)",
          "irregular": "irregular moves"}


class TremorBrain:
    def __init__(self, model_path: Path | str = MODEL, joints=range(1, 8)):
        m = json.loads(Path(model_path).read_text())
        if m["window"] != WINDOW:
            raise ValueError("model was trained with a different window")
        self.states: list[str] = m["states"]
        n = len(self.states)
        # Compact arrays: fast, and Python's garbage collector never has to walk them
        # (a plain-list model made rare 60 ms pauses in the teleop loop).
        self.trees = [(array("i", t["feature"]), array("d", t["threshold"]), array("i", t["left"]),
                       array("i", t["right"]), array("d", [v for row in t["value"] for v in row]))
                      for t in m["trees"]]
        if any(len(t[4]) != n * len(t[0]) for t in self.trees):
            raise ValueError("bad model file")
        self.step: int = m["step"]
        self.smooth: int = m["smooth"]
        self.joints = tuple(joints)
        self.reset()

    def reset(self) -> None:
        self._pos = {j: deque(maxlen=WINDOW) for j in self.joints}
        self._raw: dict[int, int] = {}
        self._t: float | None = None
        self._due: float | None = None
        self._count = 0
        self._recent: deque[list[float]] = deque(maxlen=self.smooth)
        self.state: str | None = None
        self.confidence = 0.0
        self.probs: dict[str, float] = {}     # every state's smoothed probability (live window)

    def predict_proba(self, features: list[float]) -> list[float]:
        """Average vote of all trees: one probability per state."""
        n = len(self.states)
        total = [0.0] * n
        for feat, thr, left, right, value in self.trees:
            node = 0
            while left[node] != -1:
                node = left[node] if features[feat[node]] <= thr[node] else right[node]
            for i in range(n):
                total[i] += value[node * n + i]
        return [v / len(self.trees) for v in total]

    def update(self, positions: dict[int, int], t: float) -> None:
        """Feed one tick of leader positions (raw encoder steps) taken at time t (s)."""
        if self._t is not None and t <= self._t:
            return                                   # repeated frame
        if any(not positions.get(j) for j in self.joints):
            return                                   # a joint not reported yet
        if self._due is not None and t < self._due - EARLY:
            return                                   # faster than 50 Hz: keep 50 Hz samples
        # Next sample due one period later; if we fell behind, restart the clock from now.
        self._due = self._due + PERIOD if self._due is not None and t - self._due < PERIOD else t + PERIOD
        self._t = t
        for j in self.joints:
            raw = int(positions[j])
            buf = self._pos[j]
            if buf:
                buf.append(buf[-1] + (raw - self._raw[j] + 2048) % 4096 - 2048)
            else:
                buf.append(float(raw))
            self._raw[j] = raw
        self._count += 1
        if self._count >= WINDOW and self._count % self.step == 0:
            p = self.predict_proba(window_features([list(self._pos[j]) for j in self.joints]))
            self._recent.append(p)
            avg = [sum(col) / len(self._recent) for col in zip(*self._recent)]
            best = max(range(len(avg)), key=avg.__getitem__)
            self.state, self.confidence = self.states[best], avg[best]
            self.probs = dict(zip(self.states, avg))

    def label(self) -> str:
        return "learning..." if self.state is None else f"{LABELS[self.state]} ({100 * self.confidence:.0f}%)"
