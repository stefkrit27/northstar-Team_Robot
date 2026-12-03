# Station on the Jetson (WendyOS)

The arms plug into the Jetson. Station runs there. Every laptop (Mac, Ubuntu, Windows) runs our code against it with `--server`.

```
arms --USB--> Jetson (Station, ports 8888 + 8889) <--network or Wendy tunnel-- laptops
```

**Who can use the Wendy CLI:** Ubuntu and Windows. The Wendy CLI does not support Intel Macs. The Intel Mac can still use Station over the local network (see "Connect").

## One-time setup (Ubuntu laptop, at the venue)

1. Install the Wendy CLI:
   ```bash
   curl -fsSL https://install.wendy.dev/cli.sh | bash
   ```
   (Windows: `winget install WendyLabs.Wendy --source winget`)
2. Connect the Jetson to the laptop with USB-C. Device discovery does not work on the venue (junction) Wi-Fi.
   ```bash
   wendy discover
   ```
   Press `d` to make the Jetson the default device.
3. Create an account at https://cloud.wendy.dev, then:
   ```bash
   wendy auth login
   wendy device enroll --name team-robot-jetson
   ```
   (If `wendy auth login` is unknown, use `wendy cloud login`.) Check it worked with `wendy cloud discover`.
4. In cloud.wendy.dev, invite the other two teammates to the org.
5. Put the Jetson on a network that **stays up overnight** (the venue Wi-Fi, not a phone hotspot), so it stays reachable after you leave. It asks for the password:
   ```bash
   wendy device wifi connect --ssid "<venue wifi name>"
   wendy device wifi status
   ```

## Deploy Station

Plug **both** arms into the Jetson (USB + power) first. Wendy only gives the app the serial ports that exist at deploy time (`ttyACM0`, `ttyACM1`).

```bash
cd northstar-Team_Robot/jetson
wendy device build-host enable
wendy run --build-host team-robot-jetson --detach --restart-unless-stopped
```

`--build-host` builds on the Jetson itself, so the laptop needs no Docker. If that fails, install Docker (`sudo apt install docker.io docker-buildx`) and run `wendy run --detach --restart-unless-stopped`.

Check it started (look for `NormFS server listening on 0.0.0.0:8888`):

```bash
wendy device logs --app station
```

**If you unplug or swap an arm, run `wendy run …` again.** The port access is fixed at deploy time.

## Connect from a laptop

**Same network as the Jetson** (any laptop, including the Intel Mac). Get the Jetson's IP from `wendy discover`, then:

```bash
uv run --python 3.12 --no-project python station_check.py --server <jetson-ip>
```

Web UI: `http://<jetson-ip>:8889`. The recorder and teleop take the same `--server <jetson-ip>`.

**From anywhere** (Ubuntu / Windows, needs `wendy auth login` and an org invite). Keep these two running in their own terminals:

```bash
wendy cloud tunnel 8888:8888 --device team-robot-jetson
wendy cloud tunnel 8889:8889 --device team-robot-jetson
```

Then use `--server localhost` and `http://localhost:8889`.

## Safety

Never run teleop when nobody is next to the arms. Remotely, only read data and test code.

## What is here

| File | What |
|---|---|
| `Dockerfile` | Downloads Station `v0.1.0-beta.11` for arm64 into a Debian image. Change `STATION_VERSION` to upgrade. |
| `wendy.json` | Wendy app: host networking, serial `ttyACM0` + `ttyACM1`, persistent `/data` (Station's config and recordings). |
