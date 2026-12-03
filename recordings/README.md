# Recordings (Step 5)

Real leader-arm data for the tremor remover and the AI brain. About 1 MB per minute, so commit them.

## How to record

On any laptop that can reach Station:

```bash
cd ~/hackathon-northstar/tools
uv run --python 3.12 --no-project python record_arm.py --list                      # find the leader's serial
uv run --python 3.12 --no-project python record_arm.py --bus <LEADER> --label hold_steady --who sk
```

Add `--server <ip>` if Station runs on another machine. It only reads. It never moves the arms.
The default length is 60 s. Add `--seconds 30` or `--seconds 120` where the table says so.

## What to record (per person)

| Label | Seconds | What to do |
|---|---|---|
| `hold_steady` | 60 | Hold the leader still in 3 different poses, 20 s each. |
| `move_steady` | 60 | Slow natural moves: reach, pour, draw a circle. |
| `reach_fast` | 30 | Quick reaches. No shaking. |
| `hold_shake` | 60 | Hold still and imitate a tremor (see below). Keep it going the whole time, stronger and weaker in waves. |
| `move_shake` | 60 | Slow moves with a tremor that follows the real pattern: fades when a move starts, comes back while holding. |
| `irregular` | 30 | Slow, jerky, irregular moves (dyskinesia-like). |
| `mixed` | 120 | Free mix: holds, moves, shaking on and off. Used as the test set. |

Aim for 2–3 people, so the AI brain doesn't learn only one person's hand.

## Ready-to-paste lines

Open a terminal in the `tools` folder. Set the leader serial (from `--list`) and the initials of the person moving the arm, once:

```bash
LEADER=PUT_LEADER_SERIAL_HERE; WHO=PUT_INITIALS_HERE
```

Then paste one line per recording:

```bash
uv run --python 3.12 --no-project python record_arm.py --bus $LEADER --who $WHO --label hold_steady --seconds 60
uv run --python 3.12 --no-project python record_arm.py --bus $LEADER --who $WHO --label move_steady --seconds 60
uv run --python 3.12 --no-project python record_arm.py --bus $LEADER --who $WHO --label reach_fast --seconds 30
uv run --python 3.12 --no-project python record_arm.py --bus $LEADER --who $WHO --label hold_shake --seconds 60
uv run --python 3.12 --no-project python record_arm.py --bus $LEADER --who $WHO --label move_shake --seconds 60
uv run --python 3.12 --no-project python record_arm.py --bus $LEADER --who $WHO --label irregular --seconds 30
uv run --python 3.12 --no-project python record_arm.py --bus $LEADER --who $WHO --label mixed --seconds 120
```

Next person: run only `WHO=<their initials>`, then the same lines again.

## How to imitate a Parkinson's tremor

**Where it comes from.** Parkinson's kills the brain cells that make dopamine. Without enough dopamine, a movement circuit in the brain starts pulsing on its own, 4–6 times per second. The pulse reaches the forearm muscles, and opposing muscles pull in turns (palm down, palm up, palm down…). That is the shake. It runs by itself, not on purpose.

**How to do it on the leader arm:**

1. **Shake from the forearm, not the shoulder.** Turn the palm down-up-down, like a tiny fast doorknob turn, with a little wrist bending. Keep the elbow and shoulder relaxed.
2. **Pace: about 5 full shakes per second.** A metronome app at 300 BPM helps, with one there-and-back per click.
3. **Size: the hand moves 1–3 cm.** (The first recordings were too small, about 2° on the strongest joint.)
4. **Timing, the most important part:**
   - While holding still: shake.
   - When a move starts: stop or almost stop for the first 1–2 s.
   - After holding the new position for a few seconds: let the shake fade back in over 1–2 s, not switch on.
5. **Vary the strength** in waves over 10–30 s. For a "stress" moment, count backwards from 100 in 7s out loud: the shake gets stronger.
6. **One hand only.** Keep the rhythm going while you focus on the task, as if it isn't yours.

**Don't:** shake from the shoulder (too big and too slow), shake harder while moving, or switch the shake on and off suddenly.

Facts behind this: rest tremor is 4–6 Hz and mostly forearm rotation ("pill-rolling"). It is strongest at rest, pauses at the start of a movement, and comes back after a few seconds of holding. It gets worse with stress. Doctors grade the size as under 1 cm, 1–3 cm, 3–10 cm or over 10 cm.

## File format

`<time>_<label>_<who>.csv`. Columns: `t` (seconds, Station's timestamps), `m<id>` (encoder position, 0–4095; 4096 steps = 360°).
Station sends one frame per motor, so there are about 400 rows per second, and each joint gets a new value 50 times per second.
