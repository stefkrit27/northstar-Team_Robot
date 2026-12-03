# Tremor-stabilized teleop: Embodied with North Star

Benelux Robotics Hackathon, 3–4 Dec 2026, HTC 31 Eindhoven.

A person with Parkinson's moves the ElRobot leader arm. We filter out the tremor so the follower arm moves steadily.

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
- Never commit large files: recordings, Station, or model files over a few MB.

## Run the tests

```bash
cd ~/hackathon-northstar/tremor
uv run --python 3.12 --no-project python test_tremor_filter.py   # One Euro filter (Step 3)
uv run --python 3.12 --no-project python test_synth_tremor.py    # synthetic tremor (Step 6)
uv run --python 3.12 --no-project python synth_tremor.py         # one simulated person + One Euro score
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
| `tremor/test_*.py` | Tests. Run them before you push. |
| `station/station` | NormaCore Station `0.1.0-beta.11 (79fd925)`, macOS Intel build. sha256 of the zip verified against the GitHub release. |
| `station/dataset-generator`, `station/dataset-mp4` | Dataset tools shipped in the same release. |
| `station/station.yaml` | Config Station wrote on first run (ST3215 servos, USB video, `inference/normvla`). |
| `norma-core/` | Sparse clone of github.com/norma-core/norma-core: Python client, examples, `smolvla_py`, dataset docs, ElRobot URDF. |
| `tools/station_check.py` | Read-only health check. Lists buses, motors, positions. Never sends commands. |

## Run Station

Run it from your own Terminal, not from Claude. macOS only asks for camera permission when a terminal you use starts it.

```bash
cd ~/hackathon-northstar/station
./station --web --tcp
```

Web UI: http://localhost:8889. TCP API: port 8888.

`--web --tcp` with no address listens on `0.0.0.0`, so other machines on the network can reach it. That is what you want at the event if a teammate runs the policy on their laptop. On untrusted Wi-Fi, use `--web 127.0.0.1:8889 --tcp 127.0.0.1:8888` instead.

## Check it

```bash
cd ~/hackathon-northstar/tools
uv run --python 3.12 --no-project python station_check.py
```

It exits 0 when connected and 1 when Station can't be reached. Use `--server <host>` to check a teammate's Station.

## Teleop (leader → follower)

```bash
cd ~/hackathon-northstar/norma-core/software/station/examples/st3215-remote-teleop-py
uv run --python 3.12 python main.py --leader-server localhost --leader-bus <LEADER_SERIAL> --follower-server localhost --follower-bus <FOLLOWER_SERIAL>
```

Both arms are on one Station, so `auto` will not work. Take the two bus serials from `station_check.py` or from the web UI. Ctrl+C turns follower torque off, so the arm goes limp. Hold it or rest it first.

## Known limits on Intel Macs

- Camera: on the first run macOS denied camera access (`usbvideo::osx Camera access denied`). Fix: run Station once from Terminal and click Allow. Or turn on your terminal app under System Settings → Privacy & Security → Camera.
- LeRobot: only `lerobot==0.1.0` installs on Intel Mac (Apple Silicon gets 0.7.0). PyTorch stops at 2.2.2 here.
- SmolVLA (`norma-core/software/ai/smolvla_py`): dependencies resolve with torch 2.2.2. Not run.
- Train on the Hugging Face GPUs. Run the policy on a teammate's Apple Silicon or Linux/NVIDIA machine, pointed at this Station with `--server`.

## Update Station

Station beta.11 is a prerelease from 2026-11-23. Check https://github.com/norma-core/norma-core/releases before the event and ask the organizers which version they tested.
