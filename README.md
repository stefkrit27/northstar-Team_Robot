# Hackathon setup: Embodied with North Star

Benelux Robotics Hackathon, 3–4 Dec 2026, HTC 31 Eindhoven. Set up and smoke-tested on this Intel MacBook (x86_64, macOS 15.4.1) on 2026-11-24.

## What is here

| Path | What |
|---|---|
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

## Known limits on this laptop

- Camera: on the first run macOS denied camera access (`usbvideo::osx Camera access denied`). Fix: run Station once from Terminal and click Allow. Or turn on your terminal app under System Settings → Privacy & Security → Camera.
- LeRobot: only `lerobot==0.1.0` installs on Intel Mac (Apple Silicon gets 0.7.0). PyTorch stops at 2.2.2 here.
- SmolVLA (`norma-core/software/ai/smolvla_py`): dependencies resolve with torch 2.2.2. Not run.
- Train on the Hugging Face GPUs. Run the policy on a teammate's Apple Silicon or Linux/NVIDIA machine, pointed at this Station with `--server`.

## Update Station

Station beta.11 is a prerelease from 2026-11-23. Check https://github.com/norma-core/norma-core/releases before the event and ask the organizers which version they tested.
