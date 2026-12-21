"""Regenerative Markov routing with two action groups and multiple outlets.

All actions at outlet j have identical transition probabilities. At the hub the
last half of the actions favors the right group. The target shift changes only
the group preference. The ambiguity interval in hub log odds is exact.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import betainc, expit, logit, rel_entr

from shift.tabular import softplus


def multinomial(rng, totals, prob):
    """Independent multinomials with row-specific counts and probabilities."""
    prob = np.broadcast_to(prob, (len(totals), prob.shape[-1]))
    left = totals.copy()
    result = np.zeros(prob.shape, dtype=np.int64)
    tail = np.flip(np.cumsum(prob[:, ::-1], axis=1), axis=1)
    for j in range(prob.shape[1] - 1):
        frac = prob[:, j] / np.maximum(1.0e-30, tail[:, j])
        result[:, j] = rng.binomial(left, np.clip(frac, 0.0, 1.0))
        left -= result[:, j]
    result[:, -1] = left
    return result


@dataclass
class Family:
    pi: np.ndarray
    gamma: float
    temp: float
    reset: float
    q: float
    budget: float

    @property
    def split(self):
        return self.pi.shape[1] // 2

    @property
    def hub(self):
        return (1 - self.gamma * (1 - self.reset)) / (1 + self.gamma * self.reset)

    @property
    def gates(self):
        out = len(self.pi) - 1
        assert out % 2 == 0
        return np.repeat(np.eye(2), out // 2, axis=1) * 2 / out

    def routes(self, delta):
        s = self.q + delta
        if abs(s) > 1 + 1e-12:
            raise ValueError("Shift leaves the probability simplex")
        return np.array([[1 + s, 1 - s], [1 - s, 1 + s]]) @ self.gates / 2

    def kernel(self, delta=0.0):
        n, a = self.pi.shape
        P = np.zeros((n, a, n))
        P[0, :, 1:] = np.repeat(self.routes(delta), self.split, axis=0)
        P[1:, :, 0] = self.reset
        P[1:, :, 1:] = (1 - self.reset) * np.eye(n - 1)[:, None]
        return P

    def stationary(self, pi):
        p = pi[..., 0, self.split :].sum(-1)
        out = np.stack((1 - p, p), axis=-1) @ self.routes(0.0)
        return np.concatenate((np.full(p.shape + (1,), self.reset), out), axis=-1) / (1 + self.reset)

    def geometry(self, policy):
        n, a = self.pi.shape
        pol = np.asarray(policy).reshape(-1, n, a)
        mu = self.stationary(pol)
        rho = (mu[:, :, None] * pol).reshape(len(pol), -1)
        B = (np.eye(n)[:, None, :] - self.gamma * self.kernel()).reshape(-1, n)
        G = B.T @ (rho[:, :, None] * B)
        r = self.temp * np.log(pol.reshape(len(pol), -1))
        v = np.r_[0.0, self.gates[1] - self.gates[0]]
        rhs = np.stack([-(rho * r) @ B, np.broadcast_to(v, (len(pol), n))], -1)
        sol = np.linalg.solve(G, rhs)
        ls = r + sol[:, :, 0] @ B.T
        g = self.gamma / self.temp
        slope = g * (sol[:, :, 0] @ v)
        slack = self.budget**2 - np.sum(rho * ls**2, axis=1)
        # Zero width gives the LS fallback when the fitted ball is empty.
        width = g * np.sqrt(np.maximum(0.0, slack) * (sol[:, :, 1] @ v))
        p = pol[:, 0, self.split :].sum(1)
        curvature = (1 - 2 * p) * width**2 / 6
        beta = self.temp * self.hub * p * (1 - p) * width * curvature
        sigma = self.temp * self.hub * width * np.sqrt(p * (1 - p) / mu[:, 0])
        V = (
            0.5
            * self.temp
            * (a - 1)
            * (self.hub / mu[:, 0] + (1 - self.hub) * (n - 1) * (1 + self.reset))
        )
        return dict(
            logit=logit(p),
            slope=slope,
            width=width,
            curvature=curvature,
            beta=beta,
            sigma=sigma,
            V=V,
            slack=slack,
            ls=ls.reshape(pol.shape),
        )

    def sample_counts(self, n, repeats, rng):
        """Exact stationary length-n pair counts via sums of geometric dwell times.

        After the initial residual dwell, k hub-outlet cycles finish by t iff
        Binomial(t-k, reset) >= k. Conditional on k, the path ends at the hub
        with probability k(1-reset)/(k(1-reset)+t-2k). A last incomplete
        cycle uses one hub step and one fewer failed reset. Conditional
        on the end state, extra dwell counts are a uniform weak composition.
        Grouping cells by outlet gives a Dirichlet-multinomial draw.
        """
        states, actions = self.pi.shape
        out = states - 1
        ids = np.arange(repeats)
        first = rng.choice(states, size=repeats, p=self.stationary(self.pi))
        initial = np.minimum(n, rng.geometric(self.reset, size=repeats)) * (first != 0)
        t = n - initial
        lo = np.zeros_like(t)
        hi = t // 2 + 1
        u = rng.random(repeats)
        while (hi - lo).max() > 1:
            mid = (lo + hi) // 2
            prob = betainc(np.maximum(1, mid), t - 2 * mid + 1, self.reset)
            ok = (prob > u) | (mid == 0)
            lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
        k = lo
        mass = k * (1 - self.reset)
        pr_complete = mass / np.where(t > 0, mass + (t - 2 * k), 1)
        last = (t > 0) & (rng.random(repeats) >= pr_complete)
        # Complete cycles and the possible incomplete final visit are exchangeable
        # in their labels. Draw the final label separately so it can have zero dwell.
        complete = multinomial(rng, k, self.pi[0])
        extra = multinomial(rng, last.astype(int), self.pi[0])
        routes = self.routes(0.0)

        def outlets(count):
            return multinomial(rng, count[:, : self.split].sum(1), routes[0]) + multinomial(
                rng, count[:, self.split :].sum(1), routes[1]
            )

        groups = outlets(complete)
        cells = groups + outlets(extra)
        draws = rng.gamma(cells)
        visits = groups + multinomial(rng, t - 2 * k - last, draws)
        visits[ids, first - 1] += initial
        counts = np.empty((repeats, states, actions), dtype=np.int64)
        counts[:, 0] = complete + extra
        for j in range(out):
            counts[:, j + 1] = multinomial(rng, visits[:, j], self.pi[j + 1])
        assert np.all(counts.sum((1, 2)) == n)
        return counts


def family(index, seed):
    rng = np.random.default_rng([seed, index])
    states, actions = 3 + 2 * (index % 3), 2 + 2 * ((index // 3) % 3)
    pi = rng.dirichlet(np.full(actions, 4.0), size=states)
    p = rng.uniform(0.12, 0.31)
    if index % 2:
        p = 1 - p
    for g, weight in enumerate((1 - p, p)):
        row = pi[0, g * (actions // 2) : (g + 1) * (actions // 2)]
        row *= weight / row.sum()
    temp = rng.uniform(0.6, 1.4)
    return Family(
        pi,
        rng.uniform(0.81, 0.97),
        temp,
        rng.uniform(0.24, 0.84),
        rng.uniform(-0.32, 0.32),
        temp * rng.uniform(1.6, 2.4),
    )


def half(counts):
    x = counts + 0.5
    return x / x.sum(-1, keepdims=True)


def secant(center, width):
    """Hub logit of the equal-regret policy at a fixed target."""
    with np.errstate(invalid="ignore", divide="ignore"):
        p = (softplus(center + width) - softplus(center - width)) / (2 * width)
    return np.where(width < 1e-7, center, logit(np.clip(p, 1e-15, 1 - 1e-15)))


def endpoints(m, truth, delta):
    center = truth["logit"] + delta * truth["slope"]
    radius = abs(delta) * truth["width"]
    return center + radius * np.array([-1.0, 1.0])


def kl_logit(x, y):
    return expit(x) * (x - y) + softplus(y) - softplus(x)


class Loss:
    """For a fixed target and fitted within-group conditionals, only hub odds vary."""

    def __init__(self, m, truth, policy, delta):
        p = policy[:, 0].reshape(len(policy), 2, -1)
        q = m.pi[0].reshape(2, -1)
        conditional = rel_entr(p / p.sum(2, keepdims=True), q / q.sum(1, keepdims=True)).sum(2)
        outlet = rel_entr(policy[:, 1:], m.pi[1:]).sum(2)
        self.additional = m.temp * (m.hub * conditional + (1 - m.hub) * outlet @ m.routes(delta).T)
        self.weight = m.temp * m.hub
        self.ends = endpoints(m, truth, delta)
        self.mid = secant(self.ends.mean(), (self.ends[1] - self.ends[0]) / 2)
        self.oracle = self.weight * kl_logit(self.mid, self.ends[0])

    def __call__(self, log_odds):
        z = np.asarray(log_odds)
        p = expit(z)
        other = (1 - p) * self.additional[:, 0] + p * self.additional[:, 1]
        return self.weight * kl_logit(z[..., None], self.ends) + other[..., None] - self.oracle
