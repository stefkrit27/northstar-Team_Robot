# Tremor-stabilized teleop: Embodied with North Star

Benelux Robotics Hackathon, 3–4 Dec 2026, HTC 31 Eindhoven.

A person with Parkinson's moves the ElRobot leader arm. We filter out the tremor so the follower arm moves steadily.

## Quick start: run the demo

Do [Team setup](#team-setup-do-this-once-on-your-laptop) once first. Then, on the laptop wired to both arms:

**1. Start Station** (connects to the arms):

```bash
cd ~/hackathon-northstar/station
./station --web --tcp
```

**2. Find the two bus serials** (in a new terminal):

```bash
cd ~/hackathon-northstar/tools
uv run --python 3.12 --no-project python station_check.py
```

It lists each arm's bus with its serial. Move only the leader arm to tell them apart.

**3. Start the tremor teleop** (terminal 1, from the `teleop` folder):

```bash
cd ~/hackathon-northstar/teleop
uv run --python 3.12 --no-project python tremor_teleop.py --leader-bus <LEADER_SERIAL> --follower-bus <FOLLOWER_SERIAL> --deadband 8 --responsive --live live.json
```

Press `1` for raw, `2` for One Euro or `3` for our tremor remover. `q` quits, and the follower arm goes limp, so hold it first.

**4. Open the live view** (terminal 2, also from the `teleop` folder):

```bash
cd ~/hackathon-northstar/teleop
uv run --python 3.12 --no-project python live_window.py live.json
```

It opens http://localhost:8765 in your browser. Details: [Tremor teleop](#tremor-teleop-the-demo) and [Treless live view](#treless-live-view-for-the-demo-and-the-video).

## Team setup (do this once on your laptop)

1. **Install uv** (Python tool manager), if `uv --version` fails:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
   Then open a new Terminal window.

2. **Clone this repo:**
   ```bash
   git clone https://github.com/stefkrit27/northstar-Team_Robot.git ~/hackathon-northstar
   ```

3. **Check it works.** No arms needed:
   ```bash
   cd ~/hackathon-northstar/tremor && uv run --python 3.12 --no-project python test_tremor_filter.py
   ```
   It should end with `9/9 passed`.

4. **Clone NormaCore.** Needed for the teleop example and the Station Python client:
   ```bash
   cd ~/hackathon-northstar && git clone --depth 1 https://github.com/norma-core/norma-core.git
   ```

5. **Download Station.** Only needed on the laptop wired to the arms. From the [norma-core releases](https://github.com/norma-core/norma-core/releases), get `v0.1.0-beta.11` or newer:
   - Apple Silicon Mac: `station-macos-arm64.zip`
   - Intel Mac: `station-macos-x64.zip`
   - Linux: `station-linux-amd64.tar.gz`

   Unzip it into `~/hackathon-northstar/station/`. On Linux, also run `sudo usermod -a -G dialout $USER`, then log out and back in.

`station/`, `norma-core/` and `tremor/data/` are in `.gitignore`. Each person keeps their own copy, so never commit them.

## Working together

- Run `git pull` before you start, then commit small and push often.
- One person per file, to avoid merge conflicts.
- If `git push` is rejected, run `git pull`, then push again.
- Never commit large files: Station, or model files over a few MB. Recording CSVs (about 1 MB per minute) are fine to commit.

## Run the tests

```bash
cd ~/hackathon-northstar/tremor
uv run --python 3.12 --no-project python test_tremor_filter.py   # One Euro filter (Step 3)
uv run --python 3.12 --no-project python test_synth_tremor.py    # synthetic tremor (Step 6)
uv run --python 3.12 --no-project python test_remover.py         # tremor remover (Step 7)
uv run --python 3.12 --no-project python synth_tremor.py         # one simulated person + One Euro score
cd ../tools && uv run --python 3.12 --no-project python test_record_arm.py   # recorder (needs norma-core/)
cd ../teleop && uv run --python 3.12 --no-project python test_tremor_teleop.py # tremor teleop (needs norma-core/)
cd ../brain && uv run --python 3.12 --no-project python test_brain.py           # AI brain
```

Regenerate the datasets (they are not in git):

```bash
mkdir -p data && uv run --python 3.12 --no-project python synth_tremor.py --seconds 300 --seed 1 --csv data/synthetic_seed1.csv
```

## What is here

| Path | What |
|---|---|
| `tremor/tremor_filter.py` | One Euro filter, one per motor, handles encoder wrap-around. |
| `tremor/synth_tremor.py` | Realistic synthetic Parkinson's tremor (drift, bursts, re-emergence, dyskinesia). |
| `tremor/remover.py` | **Tremor remover** (Step 7): adaptive notch, learns each joint's tremor frequency live. How and why: `tremor/TREMOR_REMOVER.md`. |
| `tremor/evaluate_remover.py` | Raw vs One Euro vs remover on simulated tremor and our recordings (Step 8 numbers). |
| `tremor/test_*.py` | Tests. Run them before you push. |
| `teleop/tremor_teleop.py` | **The demo**: leader → follower with keys for raw / One Euro / remover. |
| `teleop/live_window.py` + `live_page.html` | Treless live view (browser): mode, AI brain, shake hand → sent → robot. |
| `teleop/replay.py` | Plays our recordings through the teleop logic with a simulated follower. |
| `brain/` | **AI brain**: recognises still / moving / shaking / irregular from the leader, shown live in teleop. Display only. See `brain/README.md`. |
| `tools/station_check.py` | Read-only health check. Lists buses, motors, positions. Never sends commands. |
| `tools/record_arm.py` | Records one arm to CSV (Step 5). Read-only. See `recordings/README.md`. |
| `recordings/` | Real arm recordings (CSV). |
| `jetson/` | Station as a Wendy app on the Jetson, so every laptop can use the arms. See `jetson/README.md`. |
| `station/` | Your own Station download (not in git). |
| `norma-core/` | Your own NormaCore clone (not in git): Station Python client and teleop example. |

## Run Station

On the laptop wired to the arms:

```bash
cd ~/hackathon-northstar/station
./station --web --tcp
```

Web UI: http://localhost:8889. TCP API: port 8888.

- `--web --tcp` with no address listens on `0.0.0.0`, so teammates on the same network can connect with `--server <ip>`. On untrusted Wi-Fi, use `--web 127.0.0.1:8889 --tcp 127.0.0.1:8888` instead.
- Cameras on macOS: Station only uses external USB webcams, not the built-in camera. Start it from your own Terminal so macOS can ask for camera permission.

## Check it

```bash
cd ~/hackathon-northstar/tools
uv run --python 3.12 --no-project python station_check.py
```

It exits 0 when connected and 1 when Station can't be reached. Use `--server <host>` to check a teammate's Station.

## Record data (Step 5)

Station must be running. Open a terminal in the `tools` folder. Find the leader's serial (move only the leader to tell the two arms apart):

```bash
uv run --python 3.12 --no-project python record_arm.py --list
```

Set the leader serial and the initials of the person moving the arm, once:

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

Next person: run only `WHO=<their initials>`, then the same lines again. When done, push:

```bash
git add ../recordings/*.csv && git commit -m "Recordings ($WHO)" && git pull --rebase && git push
```

What to do in each recording, and how to imitate a Parkinson's tremor: see [recordings/README.md](recordings/README.md).

## Tremor teleop (the demo)

Leader → follower with our tremor remover, and a key to switch modes live:

```bash
cd ~/hackathon-northstar/teleop
uv run --python 3.12 --no-project python tremor_teleop.py --leader-bus <LEADER_SERIAL> --follower-bus <FOLLOWER_SERIAL> --deadband 8 --responsive
```

**Use `--responsive` for the demo.** The stock teleop gives small moves a very low acceleration (6 out of 100), so the follower physically can't follow a 4–8 Hz shake. It hides tremor by being sluggish for *every* small move, including the ones you mean. With `--responsive`, small moves get full acceleration: raw shows the real shake, and the remover (key 3) removes only the tremor while the arm stays quick.

Press a key in the terminal:

| Key | Mode |
|---|---|
| `1` | raw (no filter): shows the shake |
| `2` | One Euro (classic smoothing, our baseline) |
| `3` | remover (our tremor remover + hold smoothing) |
| `r` | forget the tremor and re-learn it (watch it lock on in ~2 s) |
| `q` | quit: follower torque turns off, so the arm goes limp. Hold it or rest it first. |

Every second it prints the mode, the strongest tremor it found (Hz, size, how much it removes), and what the AI brain sees (still / moving / shaking / irregular). The brain only displays; it never moves the arm. All filters run all the time, so switching never makes the arm jump. The gripper (motor 8) is never filtered.

- `--log run.csv` records leader, sent and follower positions (for the results slide).
- `--mode remover` starts in remover mode (default: raw).
- `--deadband`: teleop ignores leader moves smaller than this (default 20 steps, about 1.8°). Our replay says 8 shows the raw shake honestly and makes moves smoother. Try 20 vs 8 on the arms.

Without arms: `uv run --python 3.12 --no-project python test_tremor_teleop.py`, and `replay.py` (estimates how steady the follower gets, from our recordings).

### Treless live view (for the demo and the video)

A big browser page that shows the mode, what the AI brain sees (with each state's probability), the 4–8 Hz shake of your hand → sent to the robot → robot arm, and the last 30 s. It is a separate program: if it crashes or is closed, the arm keeps going. Nothing to install (Python standard library + any browser).

```bash
# terminal 1: teleop, also writing the live file 10x per second
uv run --python 3.12 --no-project python tremor_teleop.py --leader-bus <LEADER_SERIAL> --follower-bus <FOLLOWER_SERIAL> --deadband 8 --responsive --live live.json
# terminal 2: the live view, opens http://localhost:8765 in the browser
uv run --python 3.12 --no-project python live_window.py live.json
```

Run both from the `teleop` folder (same `live.json`). Keys still go to terminal 1 (click it before pressing 1 / 2 / 3). Press F11 / Ctrl+Cmd+F in the browser for fullscreen. `--demo` shows made-up data to practise without arms (the page says DEMO DATA); `--window` opens a matplotlib window instead (needs `--with matplotlib` and a desktop). Tests: `uv run --python 3.12 --no-project --with matplotlib python test_live_window.py`.

## Plain teleop (NormaCore example, no filter)

```bash
cd ~/hackathon-northstar/norma-core/software/station/examples/st3215-remote-teleop-py
uv run --python 3.12 python main.py --leader-server localhost --leader-bus <LEADER_SERIAL> --follower-server localhost --follower-bus <FOLLOWER_SERIAL>
```

Both arms are on one Station, so `auto` will not work. Take the two bus serials from `station_check.py` or from the web UI. Ctrl+C turns follower torque off, so the arm goes limp. Hold it or rest it first.
