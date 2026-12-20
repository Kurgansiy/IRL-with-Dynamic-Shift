"""A continuous state, four actions, bounded rewards and no state grid."""

from dataclasses import dataclass

import numpy as np

from .tabular import logistic, logit, minimax_coin


def log_moments(c, d):
    """Return E[X^j log(c+dX)], j=0,1,2, X uniform on [-1,1]."""
    if c <= abs(d):
        raise ValueError("The conditional probabilities must be strictly positive.")
    t = d / c
    j = np.arange(3)
    if abs(t) < 0.125:
        # Avoid cancellation near the removable singularity at d=0.
        # Terms beyond 20 have total absolute size below 1e-19.
        k = np.arange(1, 21)
        powers = j[:, None] + k
        moments = (powers % 2 == 0) / (powers + 1)
        return np.log(c) * np.array([1., 0., 1/3]) - moments @ ((-t)**k / k)
    # Integration by parts. I[k] = E[X^k / (1+tX)].
    i0 = np.arctanh(t) / t
    i1 = (1 - i0) / t
    i2 = -i1 / t
    i3 = (1/3 - i2) / t
    edge = (np.log(c + d) + (-1)**j * np.log(c - d)) / 2
    return (edge - t * np.array([i1, i2, i3])) / (j + 1)


def expected_log(p, q, tilt=0.0, power=0):
    """Integrate (1+tilt*x) x^power E_{v~p(x)} log q(v|x) under the uniform law."""
    a, b = p
    u, v = q
    plus = log_moments(u, v)
    minus = log_moments(1 - u, -v)
    delta = plus - minus
    moments = minus[:2] + a * delta[:2] + b * delta[1:]
    if power == 1 and tilt == 0:
        return moments[1]
    if power != 0:
        raise ValueError("Unsupported polynomial degree.")
    return moments[0] + tilt * moments[1]


@dataclass(frozen=True)
class Compact:
    """Steering u affects the next state. Service v affects only current utility.

    Policy = (probability of u=+, intercept and slope of Pr(v=+ | x)).
    Reward = temp * log pi + c + t*x + h*H(service) - l*log Pr(v=- | x).
    Its seven coefficients are stored in the order [pi, c, t, h, l].
    """

    gamma: float = 0.9
    temp: float = 1.0
    radius: float = 0.30  # norm slack b, equivalently M^2 = ||R_ls||^2 + b^2
    name: str = "compact"

    @staticmethod
    def truth():
        return np.array([0.6, 0.75, 0.18, 0., -0.4, 0., 0.])

    def state_moments(self, reward):
        """First two inner products of the state-only offset with 1 and x."""
        _, a, b, c, t, h, ell = reward
        service = (a, b)
        entropy = -np.array([expected_log(service, service, power=k) for k in (0, 1)])
        return np.array([c, t/3]) + h * entropy - ell * log_moments(1-a, -b)[:2]

    def optimum(self, reward, shift):
        if abs(shift) > 1:
            raise ValueError("Compact requires |shift| <= 1.")
        # Source log policy is normalized. The Bellman continuation only tilts u.
        _, first = self.state_moments(reward)
        p, a, b = reward[:3]
        return np.array([logistic(logit(p) + 2*self.gamma*shift*first/self.temp), a, b])

    def recover(self, pi):
        p, a, b = pi
        h_u = -p*np.log(p) - (1-p)*np.log1p(-p)
        # With uniform resets, B_P spans all state-only functions.
        return {
            "ls": np.r_[pi, self.temp*h_u, 0., self.temp, 0.],
            "log": np.r_[pi, 0., 0., 0., 0.],
            "anchor": np.r_[pi, -self.temp*np.log1p(-p), 0., 0., self.temp],
        }

    def endpoints(self, pi):
        center = self.recover(pi)["ls"]
        offset = np.zeros(7)
        offset[4] = np.sqrt(3) * self.radius
        return center - offset, center + offset

    def minimax(self, endpoints, shift):
        left, right = (self.optimum(r, shift) for r in endpoints)
        return np.r_[minimax_coin(left[0], right[0]), left[1:]]

    def regret(self, pi, oracle, shift):
        p, q = pi[0], oracle[0]
        # The time-zero density is uniform. After that it is 1+shift*(2p-1)*x.
        tilt = self.gamma * shift * (2*p-1)
        steering = p*np.log(p/q) + (1-p)*np.log((1-p)/(1-q))
        service = (expected_log(pi[1:], pi[1:], tilt)
                   - expected_log(pi[1:], oracle[1:], tilt))
        return self.temp * (steering + service)

    def value(self, pi, reward, shift):
        mean, first = self.state_moments(reward)
        return (mean + self.gamma*shift*(2*pi[0]-1)*first
                - self.regret(pi, reward[:3], shift))

    @staticmethod
    def sample(expert, n, rng):
        # The source kernel is an independent uniform reset.
        x = rng.uniform(-1., 1., n)
        u = rng.random(n) < expert[0]
        v = rng.random(n) < expert[1] + expert[2] * x
        return np.column_stack((x, u, v))

    @staticmethod
    def fit(pairs):
        x, u, v = pairs.T
        p = (u.sum() + 0.5) / (len(u) + 1)
        a, b = np.linalg.lstsq(np.column_stack((np.ones_like(x), x)), v, rcond=None)[0]
        # Clip fitted probabilities at both ends of the state interval.
        lo, hi = np.clip([a-b, a+b], 0.02, 0.98)
        return np.array([p, (lo+hi)/2, (hi-lo)/2])
