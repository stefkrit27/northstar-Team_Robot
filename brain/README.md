# AI brain (display only)

**What:** watches the leader arm and says what the hand is doing: **still**, **moving**, **shaking** (tremor) or **irregular moves** (dyskinesia-like). Teleop shows it live in its status line, e.g. `AI sees: shaking (tremor) (93%)`. It never moves the arm.

## How it works

1. Every 0.2 s it takes the last 2 s of all 7 joints (gripper left out).
2. It turns that into 8 numbers (`features.py`): tremor power (4–8 Hz), slow motion power, fast jitter, tremor rhythm, tremor share of all motion, speed, range of motion, and direction changes. Sensor flicker (up to 2 steps) is ignored.
3. A **random forest** (40 small decision trees that vote), trained on our recordings, picks the state. The display averages the last 1 s of guesses so it does not flicker.

Code: `features.py` (shared by training and live), `train_brain.py` (scikit-learn, trains and saves `brain_model.json`), `tremor_brain.py` (live, standard library only), `test_brain.py`.

## Data

27 labelled recordings from 5 sessions (CN, MK, and sk / sk2 / sk3, which is one person three times): 6805 moments of 2 s. The label comes from the recording type:

| Recording | State |
|---|---|
| hold_steady | still |
| move_steady, reach_fast | moving |
| hold_shake, move_shake | shaking |
| irregular | irregular |

`mixed` is not used for training: it has no label per moment.

## Results (tested honestly, on data it never saw)

| Test | Right |
|---|---|
| Whole sessions it never saw (trained on the other 4) | **87%** |
| New person: trained only on sk / sk2 / sk3, tested on MK | **85%** |

Per state: still 89%, moving 91%, shaking 88%, irregular 72% (mostly mistaken for moving).

What it looks at most: direction changes 27%, tremor share 14%, fast jitter 14%, range of motion 12%, speed 10%.

## What we tried and fixed

1. **5 states** (shaking while holding vs shaking while moving): only about 50% right on those two, because those recordings mix both on purpose (the tremor fades when a move starts). Merged into one "shaking" state.
2. **Sensor noise:** tiny ±1-step flicker on a still arm was called "shaking", because some numbers measured the *share* of tremor, not its size. Now flicker up to 2 steps is ignored and very small motion counts as no tremor. A still arm with noise is now "still".
3. **Timing:** the model learned from 50 samples a second. Fed every raw Station row (about 400 a second), it got confused. The live brain now keeps its own 50 Hz clock.
4. **Speed:** the first version stored the model as plain Python lists, and Python's garbage collector caused rare 60 ms pauses. Now it uses compact arrays: about 0.25 ms per teleop tick on average, worst about 5 ms (budget 20 ms).
5. **Same answers live:** the live code gives the same answer as scikit-learn on all 6805 moments.

## Limits

Few people (3, and one only did steady recordings), imitated tremor rather than real patients, and display only. A next step would be letting it set the remover's strength.

## Retrain (after new recordings)

```bash
cd ~/hackathon-northstar/brain
uv run --python 3.12 --no-project --with numpy --with scikit-learn python train_brain.py
uv run --python 3.12 --no-project python test_brain.py
```
