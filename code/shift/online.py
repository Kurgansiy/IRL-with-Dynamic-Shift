"""Streaming tabular LS recovery and the scalar adaptive critical game."""

from dataclasses import dataclass
from math import erf, exp, log, pi, sqrt

import numpy as np


def smooth_log(x, floor):
    """C2 continuation with bounded first and second derivatives below the floor."""
    if x >= floor:
        return log(x)
    t = (x - floor) / floor
    return log(floor) + 2 * t - np.expm1(t)


@dataclass(frozen=True)
class StreamingFit:
    reward: np.ndarray
    mean_log_reward: np.ndarray
    mean_potential: np.ndarray
    fast_policy: np.ndarray
    count: int


def online_ls(P, pairs, *, gamma, temp, floor, a=.75, b=.82,
              fast=2., slow=1., offset=64):
    """Fit one target-independent reward in a single pass over (state, action).

    P is the known source kernel of shape (states, actions, states).
    The positive floor must be below the expert's minimum probability for
    the statistical guarantees. Defaults are illustrative finite steps.
    No stationary law, target kernel or matrix solve enters training.
    """
    P = np.asarray(P, dtype=float)
    if (P.ndim != 3 or P.shape[0] != P.shape[2] or min(P.shape) == 0 or
            np.any(P < 0) or not np.allclose(P.sum(2), 1., atol=1.e-10, rtol=0.)):
        raise ValueError("Expected a stochastic source kernel of shape (n, m, n).")
    n, m, _ = P.shape
    if not (0. < gamma < 1. and 0. < temp < np.inf and 0. < floor < 1 / m):
        raise ValueError("Invalid discount, temperature or probability floor.")
    if not (.5 < a < b < 1 and 0 < slow <= fast < np.inf and
            1 <= offset < np.inf and fast <= offset**a):
        raise ValueError("Invalid TTSA step schedule.")
    q = np.full((n, m), 1 / m)
    u = np.zeros_like(q)
    f = np.zeros(n)
    # Accumulate the unchanged stretches of each u coordinate lazily.
    sum_u = np.zeros_like(u)
    last = np.zeros_like(u, dtype=np.int64)
    sum_f = np.zeros_like(f)
    count = 0
    for s, i in pairs:
        if not (isinstance(s, (int, np.integer)) and isinstance(i, (int, np.integer))
                and 0 <= s < n and 0 <= i < m):
            raise ValueError("Invalid state-action pair.")
        eta = fast / (offset + count)**a
        beta = slow / (offset + count)**b
        ell = temp * smooth_log(q[s, i], floor)
        # Both slow updates use the fast iterate before the current action.
        direction = -gamma * P[s, i]
        direction[s] += 1
        f -= beta * (direction @ f + ell) * direction
        sum_f += f
        sum_u[s, i] += (count - last[s, i]) * u[s, i]
        last[s, i] = count
        u[s, i] += beta * (ell - u[s, i])
        q[s] *= 1 - eta
        q[s, i] += eta
        count += 1
    if count == 0:
        raise ValueError("Provide at least one state-action pair.")
    mean_u = (sum_u + (count - last) * u) / count
    mean_f = sum_f / count
    reward = mean_u + mean_f[:, None] - gamma * (P @ mean_f)
    return StreamingFit(reward, mean_u, mean_f, q, count)


def folded(x):
    """E |Z + x| for standard normal Z."""
    return sqrt(2 / pi) * exp(-.5 * x*x) + x * erf(x / sqrt(2))


def _bisect(fn, lo, hi):
    """Zero on an interval where the function crosses from negative to positive."""
    for _ in range(65):
        mid = (lo + hi) / 2
        if fn(mid) <= 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _d_of_z(z):
    return z + folded(z) / (2 * erf(z / sqrt(2)))


def _turning_point():
    # The unique minimum of z + F(z)/(2 F'(z)).
    return _bisect(lambda z: 3 * erf(z / sqrt(2))**2
                   - folded(z) * sqrt(2 / pi) * exp(-z*z / 2), 0., 2.)


_TURN = _turning_point()


def critical_ratio():
    """Exact equality threshold in signal-to-noise units, evaluated by bisection."""
    m = folded(0.)**2
    z = _bisect(lambda x: folded(x) * (folded(x)**2 - m)
                - 2 * x * m * erf(x / sqrt(2)), _TURN, 3.)
    return z / (1 - m / folded(z)**2)


def _inner_peak(d):
    """Maximum of sqrt(d-z) F(z) for 0 <= z <= d."""
    left = sqrt(d) * folded(0.)
    if d <= _d_of_z(_TURN):
        return left
    z = _bisect(lambda x: _d_of_z(x) - d, _TURN, d)
    return max(left, sqrt(d - z) * folded(z))


def adaptive_constant(ratio):
    """Return optimal scaled intercept and risk divided by c*sigma.

    ratio = c**2 * abs(beta_D) / sigma. The correction in reward units
    uses d_star = sign(beta_D) * sigma * intercept.
    """
    if not 0 <= ratio < np.inf:
        raise ValueError("The signal-to-noise ratio must be finite and nonnegative.")
    if ratio <= critical_ratio():
        return ratio, folded(0.)
    d = _bisect(lambda x: _inner_peak(x) / sqrt(ratio) - folded(ratio - x),
                0., ratio)
    return d, folded(ratio - d)
