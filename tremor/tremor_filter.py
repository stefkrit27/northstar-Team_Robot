"""Tremor filters for leader -> follower teleop.

Step 3 of the tremor plan: the classic baseline, a One Euro filter.

One Euro filter (Casiez, Roussel, Vogel, CHI 2012): a low-pass filter whose
cutoff rises with speed. Slow or still hand -> low cutoff -> tremor removed.
Fast intended move -> higher cutoff -> less lag.

Positions are ST3215 encoder steps (0-4095). The encoder wraps at 4096, so
JointFilters unwraps each motor to a continuous value before filtering and
wraps the result back.

Standard library only, so it runs anywhere the teleop example runs.
"""

import math

MAX_STEPS = 4096


def _smoothing_factor(cutoff_hz: float, dt: float) -> float:
    """Exponential smoothing weight for a first-order low-pass at cutoff_hz."""
    tau = 1.0 / (2.0 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """One Euro filter for a single continuous signal.

    min_cutoff: cutoff (Hz) when the signal is still. Lower = smoother, more lag.
    beta:       how fast the cutoff rises with speed (per unit/s).
                Higher = less lag on fast moves, more tremor let through.
    d_cutoff:   cutoff (Hz) for smoothing the speed estimate itself.
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.002, d_cutoff: float = 1.0):
        if min_cutoff <= 0 or d_cutoff <= 0 or beta < 0:
            raise ValueError("min_cutoff and d_cutoff must be > 0, beta >= 0")
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x: float | None = None
        self._dx = 0.0
        self._t: float | None = None

    def __call__(self, x: float, t: float) -> float:
        """Filter sample x taken at time t (seconds). Returns the filtered value."""
        if self._x is None or self._t is None:
            self._x, self._t = x, t
            return x

        dt = t - self._t
        if dt <= 0:
            # Same or out-of-order timestamp (repeated frame): keep last output.
            return self._x

        dx = (x - self._x) / dt
        a_d = _smoothing_factor(self.d_cutoff, dt)
        self._dx = a_d * dx + (1.0 - a_d) * self._dx

        cutoff = self.min_cutoff + self.beta * abs(self._dx)
        a = _smoothing_factor(cutoff, dt)
        self._x = a * x + (1.0 - a) * self._x
        self._t = t
        return self._x


class JointFilters:
    """One filter per motor id, working on wrapping encoder positions."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.002, d_cutoff: float = 1.0):
        self.params = dict(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self._filters: dict[int, OneEuroFilter] = {}
        self._unwrapped: dict[int, float] = {}
        self._last_raw: dict[int, int] = {}

    def reset(self) -> None:
        self._filters.clear()
        self._unwrapped.clear()
        self._last_raw.clear()

    def _unwrap(self, motor_id: int, position: int) -> float:
        last = self._last_raw.get(motor_id)
        if last is None:
            value = float(position)
        else:
            delta = position - last
            if delta > MAX_STEPS // 2:
                delta -= MAX_STEPS
            elif delta < -MAX_STEPS // 2:
                delta += MAX_STEPS
            value = self._unwrapped[motor_id] + delta
        self._last_raw[motor_id] = position
        self._unwrapped[motor_id] = value
        return value

    def _make(self):
        return OneEuroFilter(**self.params)

    def filter(self, motor_id: int, position: int, t: float) -> int:
        """Filtered encoder position (0-4095) for one motor's raw position at time t."""
        f = self._filters.get(motor_id)
        if f is None:
            f = self._filters[motor_id] = self._make()
        smoothed = f(self._unwrap(motor_id, position), t)
        return int(round(smoothed)) % MAX_STEPS
