"""Train the AI brain: recognises the hand's state from the last 2 s of leader motion.

States: still / moving / shaking / irregular (dyskinesia-like).
Model: random forest (many small decision trees that vote), trained on our recordings.
Tested honestly: on whole recording sessions it never saw, and on a new person.
Saves brain_model.json, which brain.py runs live with the standard library only.

Run from ~/hackathon-northstar/brain:
    uv run --python 3.12 --no-project --with numpy --with scikit-learn python train_brain.py
"""

import csv
import glob
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

from features import NAMES, WINDOW, window_features

HERE = Path(__file__).resolve().parent
RECORDINGS = HERE.parent / "recordings"
MODEL = HERE / "brain_model.json"
STEP = 10            # a new guess every 0.2 s
SMOOTH = 5           # average the last 5 guesses (1 s)
JOINTS = range(1, 8) # gripper (m8) left out
STATES = {"hold_steady": "still", "move_steady": "moving", "reach_fast": "moving",
          "hold_shake": "shaking", "move_shake": "shaking", "irregular": "irregular"}
YOU = ("sk", "sk2", "sk3")
NEW_PERSON = "MK"


def load(path):
    """Unwrapped 50 Hz positions per joint (last row of each 20 ms Station cycle)."""
    rows = list(csv.DictReader(open(path)))
    t = [float(r["t"]) for r in rows]
    keep = [i for i in range(len(rows)) if i == len(rows) - 1 or t[i + 1] - t[i] > 0.005]
    joints = {}
    for m in JOINTS:
        raw = [int(float(rows[i][f"m{m}"])) for i in keep]
        out = [float(raw[0])]
        for a, b in zip(raw, raw[1:]):
            d = (b - a + 2048) % 4096 - 2048
            out.append(out[-1] + d)
        joints[m] = out
    return joints


def dataset():
    X, y, who, rec = [], [], [], []
    for path in sorted(glob.glob(str(RECORDINGS / "*.csv"))):
        label, person = Path(path).stem.split("_", 1)[1].rsplit("_", 1)
        if label not in STATES:          # "mixed" has no per-moment labels
            continue
        j = load(path)
        for end in range(WINDOW, len(j[1]) + 1, STEP):
            X.append(window_features([j[m][end - WINDOW:end] for m in JOINTS]))
            y.append(STATES[label]); who.append(person); rec.append(Path(path).stem)
    return np.array(X), np.array(y), np.array(who), np.array(rec)


def make_model():
    return RandomForestClassifier(n_estimators=40, max_depth=8, min_samples_leaf=5,
                                  class_weight="balanced", random_state=0, n_jobs=-1)


def smoothed_predictions(model, X, rec):
    """What the live display shows: the average of the last SMOOTH guesses."""
    P = model.predict_proba(X)
    out = np.empty(len(X), dtype=object)
    for r in set(rec):
        idx = np.where(rec == r)[0]
        for j, i in enumerate(idx):
            out[i] = model.classes_[P[idx[max(0, j - SMOOTH + 1):j + 1]].mean(0).argmax()]
    return out


def export(model):
    trees = []
    for est in model.estimators_:
        t = est.tree_
        values = t.value[:, 0, :]
        values = values / values.sum(axis=1, keepdims=True)
        trees.append({
            "feature": t.feature.tolist(),
            "threshold": [float(v) for v in t.threshold],
            "left": t.children_left.tolist(),
            "right": t.children_right.tolist(),
            "value": [[round(float(v), 4) for v in row] for row in values],
        })
    return {"states": model.classes_.tolist(), "features": NAMES, "window": WINDOW,
            "step": STEP, "smooth": SMOOTH, "trees": trees}


def main():
    X, y, who, rec = dataset()
    print(f"{len(X)} moments (2 s windows) from {len(set(rec))} recordings, {len(set(who))} sessions")

    pred = np.empty(len(X), dtype=object)
    print("\nTested on whole sessions it never saw (trained on the others):")
    for s in sorted(set(who)):
        test = who == s
        pred[test] = smoothed_predictions(make_model().fit(X[~test], y[~test]), X[test], rec[test])
        print(f"  {s:4} {np.mean(pred[test] == y[test]):.0%} right")
    print(f"  all  {np.mean(pred == y):.0%} right")

    train, test = np.isin(who, YOU), who == NEW_PERSON
    p = smoothed_predictions(make_model().fit(X[train], y[train]), X[test], rec[test])
    print(f"\nNew person: trained only on {'/'.join(YOU)}, tested on {NEW_PERSON}: {np.mean(p == y[test]):.0%} right")

    states = sorted(set(y))
    print("\nWhat it guessed (rows: truth, columns: guess), unseen sessions:")
    print("  " + " " * 10 + "".join(f"{s:>10}" for s in states))
    for s, row in zip(states, confusion_matrix(y, pred, labels=states)):
        print(f"  {s:10}" + "".join(f"{v:10}" for v in row) + f"   {row[states.index(s)] / row.sum():.0%}")

    model = make_model().fit(X, y)
    print("\nWhat it looks at most:")
    for v, n in sorted(zip(model.feature_importances_, NAMES), reverse=True):
        print(f"  {v:4.0%}  {n}")
    MODEL.write_text(json.dumps(export(model), separators=(",", ":")))
    print(f"\nSaved {MODEL.name} ({MODEL.stat().st_size // 1024} KB), trained on all {len(X)} moments.")


if __name__ == "__main__":
    main()
