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
4. **Hold smoothing (teleop uses it).** While the hand holds still with a tremor, nothing intended has to pass quickly, so it also smooths hard (2.5 Hz). This catches the shake the notch misses, because real hands wander in frequency and size. It fades out above 120 steps/s, and the smoothed value may never trail by more than 2 × the tremor's size: a bigger gap is a real move, so it lets go at once.
5. **Strength knob (0–1).** 1 = full, 0 = raw. A key, or later the AI brain, can set it.
6. **For the demo screen:** each joint reports its tremor frequency, its size and how much is being removed (`JointRemovers.status`).

## What we tested and improved (for the judges)

1. **One Euro filter** (classic baseline). It smooths everything, so it lags on intended moves and lets tremor through on fast moves (tremor looks like fast movement). On our real recordings it removed only about a third of the shake.
2. **BMFLC** (online-learned sine waves, from microsurgery research). Perfect on clean simulated tremor. On our real recordings it removed about as little as One Euro and added wobble to steady moves: real hands change their shake too fast for it to keep up at 50 Hz.
3. **Adaptive notch** (this one). Removes about twice as much shake as either, because it only needs the frequency, which stays stable, and not the size, which changes all the time.
4. **Gating.** The plain notch delayed fast intended moves. Fading it out during fast moves and when there is no tremor fixed that.
5. **Safety.** One very violent jerk (380 steps in 0.25 s) made the notch swing by 147 steps. Now the correction can never exceed what the measured tremor explains (2.8 × its size), and the strength changes smoothly. Biggest change dropped to 46 steps, for about 5 points less removal.
6. **Hold smoothing.** The notch removes one frequency, but real hands wander, so some shake was left. Extra smoothing while holding removed more, but made fast reaches start late (simulated shaky reach: worst error 47 steps vs 26 without). Capping how far the smoothed value may trail (2 × the tremor size) fixed most of that (32 steps). On our recordings the cap gives back part of the gain (76% → 69% while holding), but keeps steady moves almost untouched (change on fast reaches 3.6 steps instead of 7.9). Looser caps added only 1–2 points.

## Data note

Station sends one frame per motor (about 400 rows/s). Teleop sees one fresh value per joint every 20 ms, so the evaluation uses the last row of each 20 ms cycle (50 Hz per joint).

## Results

From `evaluate_remover.py --who sk2 sk3`. Remover settings: Q 0.8, fade at 300 steps/s, tremor threshold 1.5. **+ hold** = the remover with hold smoothing (2.5 Hz, fades at 120 steps/s, trails at most 2 × tremor size). Teleop mode 3 uses **+ hold**.

**Your recordings (sk2 + sk3, the demo person).** Shake removed is the 4–8 Hz part. Delay is for intended motion.

| Recording | One Euro: shake removed | Remover | Remover + hold | One Euro: delay | Remover | Remover + hold |
|---|---|---|---|---|---|---|
| Holding while shaking | 36% | 61% | **69%** | 18 ms | 0 ms | 3 ms |
| Moving while shaking | 30% | 60% | **66%** | 17 ms | 0 ms | 2 ms |
| Free mix | 28% | 43% | **48%** | 9 ms | 0 ms | 1 ms |

How much steady moves (no shake) were changed, RMS encoder steps (4096 steps = 360°). Lower is better:

| Steady recording | One Euro | Remover | Remover + hold |
|---|---|---|---|
| Holding still | 1.0 | 0.2 | 0.3 |
| Slow moves | 3.1 | 0.7 | 1.0 |
| Fast reaches | 3.8 | 2.2 | 3.6 |

**Follower estimate** (`teleop/replay.py`: recordings played through the real teleop logic, follower reaches each goal instantly). Shake reaching the follower, % of the leader's shake:

| Recording | Deadband | Raw | One Euro | Remover + hold |
|---|---|---|---|---|
| Holding while shaking | 20 | 73% | 50% | **38%** |
| Holding while shaking | 8 | 89% | 57% | **33%** |
| Moving while shaking | 20 | 80% | 57% | **35%** |
| Moving while shaking | 8 | 93% | 64% | **33%** |

With deadband 8, raw honestly shows the shake (89–93%) and the remover still cuts it to a third. Steady moves pass at about the same level in every mode (109–113% with deadband 8, 147–154% with 20, which adds steps).

**Simulated tremor** (true motion known, 6 simulated people). RMS error vs the true motion, in encoder steps:

| | Raw | One Euro | Remover | Remover + hold |
|---|---|---|---|---|
| Holding | 16.5 | 12.4 (25% less) | 5.8 (65% less) | **4.8 (71% less)** |
| Moving | 4.4 | 6.3 | 6.8 | 10.6 |

While moving, the filters add some error, because the simulated tremor mostly pauses during movement and the remover still remembers the last 2 s of shake. Hold smoothing adds the most there: it smooths slow moves right after shaking (lag capped at 2 × tremor size). Fading it out earlier (60 or 30 steps/s) cut this to 9.1 / 8.1 but cost 2–3 points of shake removal on the real recordings, so we kept 120. On the real steady recordings, intended moves changed about as much as with One Euro, with almost no delay.

**Speed:** about 0.5 ms per teleop tick for all 7 joints (99% of ticks under 1.2 ms, rare worst about 13 ms) on an Intel laptop, against a 20 ms budget.

**Not yet tested:** the real arms. Teleop ignores moves under 20 steps (its deadband); the replay says 8 is better for the demo. Try 20 vs 8 on the arms.
