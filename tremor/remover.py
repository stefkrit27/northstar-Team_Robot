"""Tremor remover for leader -> follower teleop (Step 7).

Adaptive notch filter, per joint:

1. Find the tremor. Every 0.2 s, look at the last 2 s of motion and find the
   strongest frequency between 4 and 8 Hz, and how big it is. This is learned
   live from the person's own hand and keeps following it.
2. Cut it out. A notch filter removes a narrow band around that frequency.
   Intended motion (mostly below 2 Hz) passes with only a few ms of delay.
3. Only when needed. The notch fades out when there is no tremor, and during
   fast intended moves (Parkinson's tremor also fades then), so intended moves
   are left untouched.
4. Optional hold smoothing (HOLD_SETTINGS, used by teleop): while holding still
   with a tremor, also smooth hard, but never trail by more than 2 x the tremor
   size, so reaches start on time.

Call once per teleop tick (about 50 Hz). We also tried an online BMFLC
canceller; on our real recordings this design removed about twice as much
shake. See TREMOR_REMOVER.md. Standard library only.
"""

import math
from collections import deque

from tremor_filter import JointFilters, _smoothing_factor

STRENGTH_CUTOFF_HZ = 1.5   # how fast the strength may change
MAX_CORRECTION = 2.8       # x tremor RMS (a sine's peak is 1.41 x its RMS)
# Settings for teleop: the remover plus hold smoothing, tuned on our recordings.
HOLD_SETTINGS = dict(hold_cutoff=2.5, hold_speed=120.0, hold_lag=2.0)


class TremorRemover:
    """Removes tremor from one signal sampled at about rate_hz.

    f_low, f_high: band searched for the tremor (Hz).
    q:             notch sharpness. Lower = wider notch, removes more, slightly more delay.
    window_s:      how much recent motion is used to find the tremor (s).
    update_s:      how often the tremor frequency is re-estimated (s).
    move_speed:    intended speed (units/s) at which the notch is half faded out.
    min_tremor:    tremor size (RMS, units) at which the notch is half on.
    hold_cutoff:   extra smoothing (Hz) while holding still with a tremor. None = off.
                   Holding still means nothing intended to delay, so it can smooth hard.
    hold_speed:    intended speed (units/s) at which the hold smoothing is half faded out.
    hold_lag:      the smoothed value may trail by at most this x tremor size. A bigger
                   gap is an intended move, so it lets go at once (no lag on reaches).
    gain:          overall strength, 0 = raw, 1 = full.
    """

    def __init__(self, f_low: float = 4.0, f_high: float = 8.0, q: float = 0.8,
                 window_s: float = 2.0, update_s: float = 0.2, rate_hz: float = 50.0,
                 move_speed: float = 300.0, min_tremor: float = 1.5,
                 hold_cutoff: float | None = None, hold_speed: float = 120.0, hold_lag: float = 2.0,
                 gain: float = 1.0):
        if not (0 < f_low < f_high < rate_hz / 2):
            raise ValueError("need 0 < f_low < f_high < rate_hz / 2")
        if q <= 0 or window_s <= 0 or update_s <= 0 or move_speed <= 0 or min_tremor <= 0:
            raise ValueError("q, window_s, update_s, move_speed and min_tremor must be > 0")
        if not 0 <= gain <= 1:
            raise ValueError("gain must be between 0 and 1")
        if (hold_cutoff is not None and hold_cutoff <= 0) or hold_speed <= 0 or hold_lag < 0:
            raise ValueError("hold_cutoff must be > 0 or None, hold_speed > 0, hold_lag >= 0")
        self.rate = rate_hz
        self.hold_cutoff = hold_cutoff
        self.hold_speed = hold_speed
        self.hold_lag = hold_lag
        self.q = q
        self.move_speed = move_speed
        self.min_tremor = min_tremor
        self.gain = gain
        self.n = max(8, int(round(window_s * rate_hz)))
        self.every = max(1, int(round(update_s * rate_hz)))
        steps = int(round((f_high - f_low) / 0.1))
        self.freqs = [f_low + i * (f_high - f_low) / steps for i in range(steps + 1)]
        hann = [0.5 - 0.5 * math.cos(2 * math.pi * k / (self.n - 1)) for k in range(self.n)]
        self._tables = [
            ([h * math.cos(2 * math.pi * f * k / rate_hz) for k, h in enumerate(hann)],
             [h * math.sin(2 * math.pi * f * k / rate_hz) for k, h in enumerate(hann)])
            for f in self.freqs
        ]
        km = (self.n - 1) / 2
        self._km = km
        self._kvar = sum((k - km) ** 2 for k in range(self.n))
        self.reset()

    def reset(self) -> None:
        self.frequency: float | None = None   # current tremor frequency (Hz), for display
        self.amplitude = 0.0                  # current tremor size (RMS units), for display
        self.strength = 0.0                   # how much is being removed right now (0-1)
        self._buf: deque[float] = deque(maxlen=self.n)
        self._count = 0
        self.offset = getattr(self, "offset", 0)   # spreads joints' estimates over ticks
        self._x1 = self._x2 = self._y1 = self._y2 = 0.0
        self._p1 = self._p2 = 0.0
        self._h1 = self._h2 = 0.0           # hold smoothing (two low-pass stages)
        self.holding = 0.0                  # how much hold smoothing is applied (0-1)
        self._t: float | None = None
        self._out = 0.0

    def _estimate(self) -> None:
        """Strongest 4-8 Hz frequency and its size over the last window."""
        buf = self._buf
        mean = sum(buf) / self.n
        slope = sum((k - self._km) * (v - mean) for k, v in enumerate(buf)) / self._kvar
        d = [v - mean - slope * (k - self._km) for k, v in enumerate(buf)]
        best_p, best_f = -1.0, self.freqs[0]
        for f, (c, s) in zip(self.freqs, self._tables):
            re = sum(ci * di for ci, di in zip(c, d))
            im = sum(si * di for si, di in zip(s, d))
            p = re * re + im * im
            if p > best_p:
                best_p, best_f = p, f
        # A sine of RMS a gives |DFT| = a * n / (2 * sqrt(2)) with a Hann window.
        self.amplitude = math.sqrt(best_p) * 2 * math.sqrt(2) / self.n
        self.frequency = best_f if self.frequency is None else 0.7 * self.frequency + 0.3 * best_f

    def __call__(self, x: float, t: float) -> float:
        """Remove tremor from sample x taken at time t (seconds). Returns the cleaned value."""
        if self._t is None:
            self._t, self._out = t, x
            self._x1 = self._x2 = self._y1 = self._y2 = self._p1 = self._p2 = self._h1 = self._h2 = x
            self._buf.append(x)
            self._count = 1
            return x
        dt = t - self._t
        if dt <= 0:
            return self._out       # repeated or out-of-order frame
        self._t = t

        self._buf.append(x)
        self._count += 1
        if len(self._buf) == self.n and (self._count + self.offset) % self.every == 0:
            self._estimate()

        if self.frequency is None:
            y = x
        else:
            # Notch biquad (RBJ cookbook) at the current tremor frequency.
            w0 = 2 * math.pi * self.frequency / self.rate
            alpha = math.sin(w0) / (2 * self.q)
            c = math.cos(w0)
            y = (x - 2 * c * self._x1 + self._x2 + 2 * c * self._y1 - (1 - alpha) * self._y2) / (1 + alpha)
        self._x2, self._x1 = self._x1, x
        self._y2, self._y1 = self._y1, y

        # Intended speed, measured on the notched signal so the tremor is not counted.
        a = _smoothing_factor(2.0, dt)
        self._p1 += a * (y - self._p1)
        prev = self._p2
        self._p2 += a * (self._p1 - self._p2)
        speed = abs(self._p2 - prev) / dt

        g_move = 1.0 / (1.0 + (speed / self.move_speed) ** 2)
        amp2 = self.amplitude ** 2
        g_tremor = amp2 / (amp2 + self.min_tremor ** 2)
        # Change strength smoothly (about 0.1 s), so the output never jumps.
        target = self.gain * g_move * g_tremor
        self.strength += _smoothing_factor(STRENGTH_CUTOFF_HZ, dt) * (target - self.strength)
        # Safety: never correct more than the measured tremor can explain. A sudden
        # big jerk is not tremor, and the notch can swing hard on it.
        limit = MAX_CORRECTION * self.amplitude
        correction = max(-limit, min(limit, x - y))
        out = x - self.strength * correction

        if self.hold_cutoff is not None:
            # Always track, so the smoothed value is ready the moment the hand stops.
            b = _smoothing_factor(self.hold_cutoff, dt)
            self._h1 += b * (out - self._h1)
            self._h2 += b * (self._h1 - self._h2)
            gap = self._h2 - out
            allowed = self.hold_lag * self.amplitude
            if abs(gap) > allowed:
                shift = gap - math.copysign(allowed, gap)
                self._h1 -= shift
                self._h2 -= shift
            target = g_tremor * self.gain / (1.0 + (speed / self.hold_speed) ** 2)
            self.holding += _smoothing_factor(STRENGTH_CUTOFF_HZ, dt) * (target - self.holding)
            out += self.holding * (self._h2 - out)
        self._out = out
        return self._out


class JointRemovers(JointFilters):
    """One TremorRemover per motor id, on wrapping encoder positions.

    Same interface as JointFilters: filter(motor_id, position, t) -> int.
    """

    def __init__(self, **params):
        super().__init__()
        TremorRemover(**params)  # validate early
        self.params = params

    def _make(self) -> TremorRemover:
        f = TremorRemover(**self.params)
        f.offset = len(self._filters)   # each joint re-estimates on a different tick
        return f

    def set_gain(self, gain: float) -> None:
        if not 0 <= gain <= 1:
            raise ValueError("gain must be between 0 and 1")
        self.params["gain"] = gain
        for f in self._filters.values():
            f.gain = gain

    def status(self, motor_id: int) -> tuple[float | None, float, float]:
        """(tremor Hz, tremor size, strength 0-1) for one joint, for the demo screen."""
        f = self._filters.get(motor_id)
        return (None, 0.0, 0.0) if f is None else (f.frequency, f.amplitude, f.strength)
