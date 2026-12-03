# Tremor remover (Step 7)

**Goal:** the person shakes the leader, the follower moves steadily, and intended moves get **no noticeable delay**.

Code: `remover.py` (`TremorRemover` for one signal, `JointRemovers` for all joints, same interface as `JointFilters`). Tests: `test_remover.py`. Comparison: `evaluate_remover.py`.

## How it works (adaptive notch filter)

The leader position, per joint, 50 times a second = **intended motion** (mostly below 2 Hz) + **tremor** (4–8 shakes per second).

1. **Find the tremor.** Every 0.2 s, look at the last 2 s of motion and find the strongest frequency between 4 and 8 Hz, and how big it is. This is learned live from the person's own hand and keeps following it as it drifts.
2. **Cut it out.** A notch filter removes a narrow band around that frequency. Everything else passes, so intended motion gets only a few ms of delay.
3. **Only when needed.**
   - No tremor: the notch fades out.
   - Fast intended move: the notch fades out too. Parkinson's tremor also fades during movement, so little is lost.
4. **Strength knob (0–1).** 1 = full, 0 = raw. A key, or later the AI brain, can set it.
5. **For the demo screen:** each joint reports its tremor frequency, its size and how much is being removed (`JointRemovers.status`).

## What we tested and improved (for the judges)

1. **One Euro filter** (classic baseline). It smooths everything, so it lags on intended moves and lets tremor through on fast moves (tremor looks like fast movement). On our real recordings it removed only about a third of the shake.
2. **BMFLC** (online-learned sine waves, from microsurgery research). Perfect on clean simulated tremor. On our real recordings it removed about as little as One Euro and added wobble to steady moves: real hands change their shake too fast for it to keep up at 50 Hz.
3. **Adaptive notch** (this one). Removes about twice as much shake as either, because it only needs the frequency, which stays stable, and not the size, which changes all the time.
4. **Gating.** The plain notch delayed fast intended moves. Fading it out during fast moves and when there is no tremor fixed that.
5. **Safety.** One very violent jerk (380 steps in 0.25 s) made the notch swing by 147 steps. Now the correction can never exceed what the measured tremor explains (2.8 × its size), and the strength changes smoothly. Biggest change dropped to 46 steps, for about 5 points less removal.

## Data note

Station sends one frame per motor (about 400 rows/s). Teleop sees one fresh value per joint every 20 ms, so the evaluation uses the last row of each 20 ms cycle (50 Hz per joint).

## Results

From `evaluate_remover.py`, final settings (Q 0.8, fade at 300 steps/s, tremor threshold 1.5).

**Your recordings (sk2 + sk3, the demo person).** Shake removed is the 4–8 Hz part. Change is how much intended moves were altered (RMS encoder steps; 4096 steps = 360°).

| Recording | One Euro: shake removed | Remover: shake removed | One Euro: delay | Remover: delay |
|---|---|---|---|---|
| Holding while shaking | 36% | **61%** | 18 ms | **0 ms** |
| Moving while shaking | 30% | **60%** | 17 ms | **0 ms** |
| Free mix | 28% | **43%** | 9 ms | **0 ms** |

| Steady recording (no shake) | One Euro: change | Remover: change |
|---|---|---|
| Holding still | 1.0 | **0.2** |
| Slow moves | 3.1 | **0.7** |
| Fast reaches | 3.8 | **2.2** |

**Simulated tremor** (true motion known, 6 simulated people). RMS error vs the true motion, in encoder steps:

| | Raw | One Euro | Remover |
|---|---|---|---|
| Holding | 16.5 | 12.4 (25% less) | **5.8 (65% less)** |
| Moving | 4.4 | 6.3 | 6.8 |

While moving, both filters add a little error, because the simulated tremor mostly pauses during movement. On the real recordings, the remover changed intended moves less than One Euro did.

**Speed:** about 0.5 ms per teleop tick for all 7 joints (worst 1.5 ms) on an Intel laptop, against a 20 ms budget.

**Not yet tested:** the real arms. Teleop ignores moves under 20 steps (its deadband). Test whether to lower it so raw mode honestly shows the shake.
