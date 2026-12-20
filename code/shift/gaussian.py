"""Discounted soft control on R x R. All integrals are Gaussian moments."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Gaussian:
    """Action given x has law N(gain * x, variance)."""

    gain: float
    variance: float


@dataclass(frozen=True)
class Quadratic:
    """Reward z'Qz + constant for z = (state, action)."""

    Q: np.ndarray
    constant: float = 0.0

    def __add__(self, other):
        return Quadratic(self.Q + other.Q, self.constant + other.constant)

    def __mul__(self, scale):
        return Quadratic(self.Q * scale, self.constant * scale)


@dataclass(frozen=True)
class LinearGaussian:
    """The source has actuator gain b. Only b changes at deployment."""

    gamma: float = 0.9
    temp: float = 1.0
    alpha: float = 0.72
    b: float = 1.0
    noise_sd: float = 0.35
    budget: float = 0.75
    name: str = "gaussian"

    @staticmethod
    def truth():
        # A standard regulator cost specified before fitting the expert.
        return Quadratic(-0.5 * np.eye(2))

    def riccati(self, reward, shift):
        """Solve for V(x) = p*x^2 + constant and select the stabilizing root."""
        a, b, g = self.alpha, self.b + shift, self.gamma
        A, C, B = reward.Q[0, 0], reward.Q[1, 1], reward.Q[0, 1]
        coeffs = [g * b**2, C + g * (2*a*b*B - a*a*C - b*b*A), B*B - A*C]
        solutions = []
        for root in np.roots(coeffs):
            if not np.isreal(root):
                continue
            p = float(root.real)
            T = reward.Q + g * p * np.outer([a, b], [a, b])
            if T[1, 1] >= 0:
                continue
            gain = -T[0, 1] / T[1, 1]
            if g * (a + b * gain)**2 < 1:
                pi = Gaussian(gain, -self.temp / (2 * T[1, 1]))
                solutions.append((p, pi))
        if len(solutions) != 1:
            raise ValueError(f"Expected one stabilizing Riccati root at shift {shift}.")
        return solutions[0]

    def optimum(self, reward, shift):
        return self.riccati(reward, shift)[1]

    def moment(self, pi, shift):
        """Discounted E[X^2] with initial law N(0, 1)."""
        b = self.b + shift
        den = 1 - self.gamma * (self.alpha + b * pi.gain)**2
        if den <= 0:
            raise ValueError("The evaluated policy has infinite discounted second moment.")
        return (1 - self.gamma + self.gamma * (self.noise_sd**2 + b*b*pi.variance)) / den

    def value(self, pi, reward, shift):
        vec = np.array([1, pi.gain])
        current = self.moment(pi, shift) * (vec @ reward.Q @ vec)
        entropy = 0.5 * np.log(2 * np.pi * np.e * pi.variance)
        return current + pi.variance * reward.Q[1, 1] + reward.constant + self.temp * entropy

    def regret(self, pi, oracle, shift):
        """Expected conditional KL in closed form, stable for close variances."""
        z = (pi.variance - oracle.variance) / oracle.variance
        mean_term = self.moment(pi, shift) * (pi.gain - oracle.gain)**2 / oracle.variance
        return self.temp / 2 * (z - np.log1p(z) + mean_term)

    def stationary_variance(self, pi):
        phi = self.alpha + self.b * pi.gain
        if abs(phi) >= 1:
            raise ValueError("Fitted source dynamics are not stationary. Use a longer trajectory.")
        return (self.b**2 * pi.variance + self.noise_sd**2) / (1 - phi**2)

    def geometry(self, pi):
        """Center the log density and project on B_P(x^2/tau^2 - 1).

        The remainder is orthogonal to all square-integrable potentials:
        conditional expectations given X or X' are even, centered quadratics.
        We deliberately restrict the adversary to even quadratic rewards.
        """
        tau2 = self.stationary_variance(pi)
        g, phi = self.gamma, self.alpha + self.b * pi.gain
        u2 = self.b**2 * pi.variance / tau2
        v = 2*(1 - g*phi**2)**2 + 4*g*g*phi**2*u2 + 2*g*g*u2**2
        c_ls = -self.temp * g * u2 / v
        direction = np.array([-pi.gain, 1.0])
        centered = Quadratic(-self.temp * np.outer(direction, direction) / (2*pi.variance),
                             self.temp / 2)
        dynamics = np.array([self.alpha, self.b])
        shaping = Quadratic((np.diag([1., 0.]) - g*np.outer(dynamics, dynamics)) / tau2,
                            g - 1 - g * self.noise_sd**2 / tau2)
        return centered, shaping, c_ls, v

    def recover(self, pi):
        log_center, shaping, c_ls, _ = self.geometry(pi)
        # Undo centering for the raw log-density baseline.
        raw = Quadratic(log_center.Q, -self.temp * np.log(2*np.pi*pi.variance) / 2)
        # The anchor imposes R(x,0)=0 for all x, including the constant.
        c_anchor = -raw.Q[0, 0] / shaping.Q[0, 0]
        return {
            "ls": log_center + shaping * c_ls,
            "log": raw,
            "anchor": Quadratic(raw.Q + c_anchor * shaping.Q),
        }

    def endpoints(self, pi):
        centered, shaping, c_ls, v = self.geometry(pi)
        slack = self.budget**2 - (self.temp**2 / 2 - v * c_ls**2)
        if slack < 0:
            raise ValueError("Empty ambiguity set. Increase the Gaussian budget.")
        h = np.sqrt(slack / v)
        return centered + shaping * (c_ls - h), centered + shaping * (c_ls + h)

    def minimax(self, endpoints, shift):
        """Bisection on the mixture weight equating the two endpoint regrets."""
        lo, hi = 0.0, 1.0
        opt_l, opt_r = (self.optimum(r, shift) for r in endpoints)
        for _ in range(52):
            t = (lo + hi) / 2
            pi = self.optimum(endpoints[0] * (1 - t) + endpoints[1] * t, shift)
            if self.regret(pi, opt_l, shift) > self.regret(pi, opt_r, shift):
                hi = t
            else:
                lo = t
        return pi

    def sample(self, expert, n, rng):
        x = rng.normal(scale=np.sqrt(self.stationary_variance(expert)))
        action_noise = rng.normal(scale=np.sqrt(expert.variance), size=n)
        state_noise = rng.normal(scale=self.noise_sd, size=n)
        pairs = np.empty((n, 2))
        for t in range(n):
            action = expert.gain * x + action_noise[t]
            pairs[t] = x, action
            x = self.alpha * x + self.b * action + state_noise[t]
        return pairs

    @staticmethod
    def fit(pairs):
        """Conditional Gaussian MLE, no access to the population moments."""
        x, a = pairs.T
        gain = np.sum(x * a) / np.sum(x * x)
        return Gaussian(gain, np.mean((a - gain*x)**2))
