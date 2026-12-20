"""Three-state routing problem. Rows are states (hub, L, R), columns are (-, +)."""

from dataclasses import dataclass

import numpy as np


def softplus(z):
    return np.logaddexp(0.0, z)


def logistic(z):
    return np.exp(-softplus(-z))


def logit(p):
    return np.log(p) - np.log1p(-p)


def minimax_coin(p, q):
    """Bernoulli decision with equal KL to two endpoint laws."""
    lo, hi = logit(p), logit(q)
    if abs(hi - lo) < 1e-9:
        return logistic((lo + hi) / 2)
    return (softplus(hi) - softplus(lo)) / (hi - lo)


@dataclass(frozen=True)
class Routing:
    """A binary routing decision, followed by a geometric dwell at an outlet."""

    gamma: float = 0.9
    temp: float = 1.0
    routing: float = -0.25
    reset: float = 0.65
    budget: float = 0.50
    name: str = "routing"

    def kernel(self, shift=0.0):
        q, r = self.routing + shift, self.reset
        if not -1 <= q <= 1:
            raise ValueError("Routing requires |routing + shift| <= 1.")
        p = np.zeros((3, 2, 3))
        p[0, :, 2] = (1 + q * np.array([-1.0, 1.0])) / 2
        p[0, :, 1] = 1 - p[0, :, 2]
        p[1:, :, 0] = r
        p[1, :, 1] = p[2, :, 2] = 1 - r
        return p

    @staticmethod
    def truth():
        # Hand-specified cost of service in R. The learner never sees this table.
        return np.array([[0., 0.], [0., 0.], [-3., -0.4]])

    def optimum(self, reward, shift):
        """Exact soft optimum. The common continuation to the hub cancels."""
        self.kernel(shift)  # Check admissibility.
        q = self.routing + shift
        score = reward / self.temp
        z = np.logaddexp(score[:, 0], score[:, 1])
        ell = score[:, 1] - score[:, 0]
        ell[0] += self.gamma * q * (z[2] - z[1]) / (1 - self.gamma * (1 - self.reset))
        return np.column_stack((logistic(-ell), logistic(ell)))

    def stationary(self, pi):
        """Stationary state-action law for the source kernel and supplied policy."""
        outlet = pi[0] @ self.kernel()[0, :, 1:]
        state = np.r_[self.reset, outlet] / (1 + self.reset)
        return state[:, None] * pi

    def occupancy(self, pi, shift):
        """Normalized discounted target occupancy starting at the hub."""
        hub = (1 - self.gamma * (1 - self.reset)) / (1 + self.gamma * self.reset)
        outlet = pi[0] @ self.kernel(shift)[0, :, 1:]
        return np.r_[hub, (1 - hub) * outlet][:, None] * pi

    def value(self, pi, reward, shift):
        return np.sum(self.occupancy(pi, shift) * (reward - self.temp * np.log(pi)))

    def regret(self, pi, oracle, shift):
        # Soft performance difference lemma, using the candidate's occupancy.
        return self.temp * np.sum(self.occupancy(pi, shift) * np.log(pi / oracle))

    def geometry(self, pi):
        rho = self.stationary(pi).ravel()
        B = (np.eye(3)[:, None, :] - self.gamma * self.kernel()).reshape(-1, 3)
        gram = B.T @ (rho[:, None] * B)
        log_reward = self.temp * np.log(pi).ravel()
        f = np.linalg.solve(gram, -B.T @ (rho * log_reward))
        return rho, B, gram, f

    def recover(self, pi):
        """Fit representatives without any target or reward observations."""
        _, B, _, f = self.geometry(pi)
        log_reward = self.temp * np.log(pi).ravel()
        anchor = np.linalg.solve(B[::2], -log_reward[::2])
        return {
            "ls": (log_reward + B @ f).reshape(3, 2),
            "log": log_reward.reshape(3, 2),
            "anchor": (log_reward + B @ anchor).reshape(3, 2),
        }

    def endpoints(self, pi):
        """Extreme R-minus-L potentials over the entire compatible norm ball."""
        rho, B, gram, _ = self.geometry(pi)
        center = self.recover(pi)["ls"].ravel()
        slack = self.budget**2 - rho @ center**2
        if slack < 0:
            raise ValueError("Empty ambiguity set. Increase the routing budget.")
        direction = np.array([0., -1., 1.])
        g = np.linalg.solve(gram, direction)
        offset = (B @ g) * np.sqrt(slack / (direction @ g))
        return (center - offset).reshape(3, 2), (center + offset).reshape(3, 2)

    def local_coefficient(self, pi):
        """Predict lim I(delta)/delta^2 via the differentiated Bellman equation."""
        rho, B, gram, _ = self.geometry(pi)
        slack = self.budget**2 - rho @ self.recover(pi)["ls"].ravel()**2
        if slack < 0:
            raise ValueError("Empty ambiguity set.")
        P = self.kernel()
        D = (self.kernel(0.5) - P).reshape(-1, 3) / 0.5
        # Conditional expectation of a state-action function under pi.
        avg = (np.eye(3)[:, :, None] * pi[None, :, :]).reshape(3, -1)
        derivative = np.linalg.solve(avg @ B, avg @ D)
        residual = D - B @ derivative
        occ = self.occupancy(pi, 0.).ravel()
        hessian = residual.T @ (occ[:, None] * residual) / self.temp
        inv_L = np.linalg.solve(np.linalg.cholesky(gram), np.eye(3))
        top = np.linalg.eigvalsh(inv_L @ hessian @ inv_L.T)[-1]
        return self.gamma**2 * slack * top / 2

    def minimax(self, endpoints, shift):
        """Match both endpoint regrets via a secant of the log partition."""
        left, right = (self.optimum(r, shift) for r in endpoints)
        prob = minimax_coin(left[0, 1], right[0, 1])
        pi = left.copy()
        pi[0] = [1 - prob, prob]
        return pi

    def sample(self, expert, n, rng):
        """One stationary source trajectory, including possibly repeated outlets."""
        p = self.kernel()
        state = rng.choice(3, p=self.stationary(expert).sum(axis=1))
        u, v = rng.random((2, n))
        pairs = np.empty((n, 2), dtype=int)
        for t in range(n):
            action = int(u[t] < expert[state, 1])
            pairs[t] = state, action
            if state == 0:
                state = 2 if v[t] < p[0, action, 2] else 1
            elif v[t] < self.reset:
                state = 0
        return pairs

    @staticmethod
    def fit(pairs):
        """Conditional frequencies with a Jeffreys half-count for each action."""
        ids = 2 * pairs[:, 0] + pairs[:, 1]
        counts = np.bincount(ids, minlength=6).reshape(3, 2) + 0.5
        return counts / counts.sum(axis=1, keepdims=True)
