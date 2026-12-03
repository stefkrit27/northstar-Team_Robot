# Recordings (Step 5)

Real leader-arm data for the tremor remover and the AI brain. Small CSVs (about 50 KB per minute), so commit them.

## How to record

On any laptop that can reach Station:

```bash
cd ~/hackathon-northstar/tools
uv run --python 3.12 --no-project python record_arm.py --list                      # find the leader's serial
uv run --python 3.12 --no-project python record_arm.py --bus <LEADER> --label hold_steady --who sk
```

Add `--server <ip>` if Station runs on another machine. It only reads. It never moves the arms.

## What to record (per person)

| Label | Seconds | What to do |
|---|---|---|
| `hold_steady` | 60 | Hold the leader still in 3 different poses, 20 s each. |
| `move_steady` | 60 | Slow natural moves: reach, pour, draw a circle. |
| `reach_fast` | 30 | Quick reaches. No shaking. |
| `hold_shake` | 60 | Hold still and imitate a tremor: small wrist shake, about 5 per second. Change the strength now and then. |
| `move_shake` | 60 | Slow moves while shaking. |
| `irregular` | 30 | Slow, jerky, irregular moves (dyskinesia-like). |
| `mixed` | 120 | Free mix: holds, moves, shaking on and off. Used as the test set. |

Aim for 2–3 people, so the AI brain doesn't learn only one person's hand.

## File format

`<time>_<label>_<who>.csv`. Columns: `t` (seconds, Station's timestamps), `m<id>` (encoder position, 0–4095).
