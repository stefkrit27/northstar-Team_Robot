"""Features the AI brain looks at: the last 2 s of all arm joints -> 8 numbers.

Standard library only, so live teleop needs no extra installs, and training and
live use exactly the same code.
"""

import math

RATE_HZ = 50.0        # teleop sees each joint 50 times a second
WINDOW = 100          # 2 s of samples
FREQS = list(range(1, 13))   # 1..12 Hz
TREMOR = range(4, 9)         # 4-8 Hz (Parkinson's tremor)
SMOOTH = 5                   # 0.1 s moving average for "intended" motion
MIN_SPEED = 50.0             # steps/s: slower counts as standing still (sensor noise)
FLOOR = 1.0                  # power of a ~4-step shake: smaller motion is treated as noise
NOISE_STEPS = 2              # sensor flicker (up to 2 steps) is ignored

NAMES = [
    "tremor power (4-8 Hz)",
    "slow motion power (1-3 Hz)",
    "fast jitter power (9-12 Hz)",
    "tremor rhythm (peak vs band)",
    "tremor share of all motion",
    "speed",
    "range of motion",
    "direction changes",
]

_HANN = [0.5 - 0.5 * math.cos(2 * math.pi * k / (WINDOW - 1)) for k in range(WINDOW)]
_TABLES = [
    ([h * math.cos(2 * math.pi * f * k / RATE_HZ) for k, h in enumerate(_HANN)],
     [h * math.sin(2 * math.pi * f * k / RATE_HZ) for k, h in enumerate(_HANN)])
    for f in FREQS
]
_KM = (WINDOW - 1) / 2
_KVAR = sum((k - _KM) ** 2 for k in range(WINDOW))


def _detrend(xs):
    mean = sum(xs) / WINDOW
    slope = sum((k - _KM) * (v - mean) for k, v in enumerate(xs)) / _KVAR
    return [v - mean - slope * (k - _KM) for k, v in enumerate(xs)]


def _ignore_flicker(xs):
    """Hold the value until it moves more than NOISE_STEPS (sensor flicker is not motion)."""
    held, out = xs[0], []
    for v in xs:
        if abs(v - held) > NOISE_STEPS:
            held = v
        out.append(held)
    return out


def window_features(joints: list[list[float]]) -> list[float]:
    """joints: for each joint, its last WINDOW positions (unwrapped encoder steps)."""
    power = [0.0] * len(FREQS)
    speed = rng = reversals = 0.0
    for xs in joints:
        if len(xs) != WINDOW:
            raise ValueError(f"need {WINDOW} samples per joint")
        xs = _ignore_flicker(xs)
        d = _detrend(xs)
        for i, (c, s) in enumerate(_TABLES):
            re = sum(ci * di for ci, di in zip(c, d))
            im = sum(si * di for si, di in zip(s, d))
            power[i] += (re * re + im * im) / (WINDOW * WINDOW)
        # Intended motion: 0.1 s moving average, then its speed and direction changes.
        sm = [sum(xs[k:k + SMOOTH]) / SMOOTH for k in range(WINDOW - SMOOTH + 1)]
        v = [(b - a) * RATE_HZ for a, b in zip(sm, sm[1:])]
        speed += sum(abs(x) for x in v) / len(v)
        rng += max(sm) - min(sm)
        moving = [x for x in v if abs(x) > MIN_SPEED]   # ignore standing still
        reversals += sum(1 for a, b in zip(moving, moving[1:]) if a * b < 0)
    band = [power[f - 1] for f in TREMOR]
    tremor = sum(band)
    slow = sum(power[0:3])
    fast = sum(power[8:12])
    rhythm = max(band) / (tremor / len(band) + FLOOR)
    return [
        math.log1p(tremor),
        math.log1p(slow),
        math.log1p(fast),
        rhythm,
        tremor / (tremor + slow + fast + FLOOR),
        math.log1p(speed),
        math.log1p(rng),
        reversals,
    ]
