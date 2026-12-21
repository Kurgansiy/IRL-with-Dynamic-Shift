"""Sparse discounted routing on TNTP graphs with explicit uniform trip resets.

Drop the action-independent uniform reset in the Bellman equation and use
alpha = gamma*(1-reset). Starting from uniform, normalized discounted pair
occupancies are unchanged. Shaping spaces are identical up to constants.
"""

from dataclasses import dataclass

import networkx as nx
import numpy as np
from numba import njit
from scipy import sparse
from scipy.optimize import brentq
from scipy.sparse.linalg import splu
from scipy.special import xlogy

from .common import save_arrays, save_csv, seed_for
from .networks import network


@njit(cache=True)
def bellman(offsets, end, delay, alpha, reward):
    """Temperature 1. Return normalized value and soft-optimal edge probabilities."""
    n = len(offsets) - 1
    v, w = np.zeros(n), np.zeros(n)
    pol = np.empty(len(end))
    for _ in range(500):
        lo, hi = 1.0e100, -1.0e100
        for i in range(n):
            start, stop = offsets[i], offsets[i + 1]
            peak = -1.0e100
            for e in range(start, stop):
                pol[e] = reward[e] + alpha * ((1 - delay[e]) * v[end[e]] + delay[e] * v[i])
                peak = max(peak, pol[e])
            z = 0.0
            for e in range(start, stop):
                pol[e] = np.exp(pol[e] - peak)
                z += pol[e]
            w[i] = peak + np.log(z)
            lo = min(lo, w[i] - v[i])
            hi = max(hi, w[i] - v[i])
        if hi - lo < 2.0e-12:
            for i in range(n):
                z = pol[offsets[i] : offsets[i + 1]].sum()
                for e in range(offsets[i], offsets[i + 1]):
                    pol[e] /= z
            return (1 - alpha) * v.mean() + (hi + lo) / 2, pol
        w -= w[0]
        v, w = w, v
    raise ArithmeticError("Bellman residual did not converge")


@njit(cache=True)
def flow(offsets, end, delay, discount, pi):
    n = len(offsets) - 1
    d, v = np.full(n, 1 / n), np.empty(n)
    for _ in range(600):
        v[:] = (1 - discount) / n
        for i in range(n):
            for e in range(offsets[i], offsets[i + 1]):
                mass = discount * d[i] * pi[e]
                v[end[e]] += mass * (1 - delay[e])
                v[i] += mass * delay[e]
        if np.abs(v - d).sum() < 1.0e-13:
            return v
        v, d = d, v
    raise ArithmeticError("Occupancy residual did not converge")


@njit(cache=True)
def trajectory(offsets, end, pi, reset, delay, initial, n, seed):
    np.random.seed(seed)
    s = np.searchsorted(np.cumsum(initial), np.random.random())
    counts = np.zeros(len(pi), dtype=np.int64)
    for _ in range(n):
        u = np.random.random()
        e = offsets[s]
        while e + 1 < offsets[s + 1] and u > pi[e]:
            u -= pi[e]
            e += 1
        counts[e] += 1
        if np.random.random() < reset:
            s = np.random.randint(len(initial))
        elif np.random.random() > delay[e]:
            s = end[e]
    return counts


@dataclass
class Plan:
    value: float
    pi: np.ndarray
    d: np.ndarray


class City:
    gamma = 0.9
    reset = 0.15
    alpha = gamma * (1 - reset)

    def __init__(self, name, cache, seed, offline=True, visits=200, centrality=24):
        s, t, time, xy = network(name, cache, offline)
        self.s, self.t, self.xy = s, t, xy
        self.n = len(xy)
        self.edges = len(s)
        self.offsets = np.r_[0, np.cumsum(np.bincount(s, minlength=self.n))]
        self.delay = np.full(len(s), 0.08)
        self.B = sparse.csr_matrix(
            (np.ones(len(s)) * (1 - self.alpha * 0.08), (np.arange(len(s)), s)), shape=(len(s), self.n)
        )
        self.B -= sparse.csr_matrix(
            (np.full(len(s), self.alpha * 0.92), (np.arange(len(s)), t)), shape=self.B.shape
        )
        # Simulated preference for fast roads and recurring destinations. All
        # attributes are fixed when a road is delayed. A step consumes time.
        rng = np.random.default_rng(seed)
        goal = rng.choice(self.n, max(1, self.n // 20), replace=False)
        travel = np.log1p(np.maximum(time, 0) / np.median(time[time > 0]))
        reward = -0.56 * np.minimum(3.0, travel) + 0.9 * np.isin(t, goal) - 0.25
        v0, pi = bellman(self.offsets, t, self.delay, self.alpha, reward)
        stat = self.stationary(pi)
        # The budget is specified independently of the expert and the held-out targets.
        self.budget = 2.0
        self.reward = reward
        self.pi, self.rho = pi, stat[s] * pi
        self.gram, self.f, self.slack = self.fit(pi, self.rho)
        self.log = np.log(pi)
        # Recover the potential of the prescribed reward in reduced coordinates.
        self.true_f = self.gram.solve(self.B.T @ (self.rho * (reward - self.log)))
        np.testing.assert_allclose(self.log + self.B @ self.true_f, reward, atol=1.0e-9)
        assert self.slack > 0 and self.rho @ reward**2 <= self.budget**2
        Ppi = sparse.csr_matrix((pi, (s, np.arange(len(s)))), shape=(self.n, len(s)))
        self.inverse = splu((Ppi @ self.B).tocsc())
        self.d0 = flow(self.offsets, t, self.delay, self.alpha, pi)[s] * pi
        self.samples = visits * len(s)
        self.counts = trajectory(
            self.offsets, t, pi, self.reset, self.delay, stat, self.samples, seed_for(seed, "pairs")
        )
        freq = self.counts + 0.5
        self.fit_pi = freq / np.bincount(s, freq)[s]
        self.fit_log = np.log(self.fit_pi)
        fit_rho = self.stationary(self.fit_pi)[s] * self.fit_pi
        self.fit_gram, self.fit_f, self.fit_slack = self.fit(self.fit_pi, fit_rho)
        self.anchor = splu(self.B[self.offsets[:-1]].tocsc()).solve(-self.fit_log[self.offsets[:-1]])
        graph = nx.DiGraph()
        graph.add_edges_from(zip(s.tolist(), t.tolist()))
        scores = nx.edge_betweenness_centrality(graph, k=min(centrality, self.n), seed=seed)
        self.centrality = np.array([scores[i, j] for i, j in zip(s, t)])

    def stationary(self, pi):
        return flow(self.offsets, self.t, self.delay, 1 - self.reset, pi)

    def fit(self, pi, rho):
        gram = splu((self.B.T @ self.B.multiply(rho[:, None])).tocsc())
        f = gram.solve(-(self.B.T @ (rho * np.log(pi))))
        ls = np.log(pi) + self.B @ f
        return gram, f, self.budget**2 - rho @ ls**2

    def plan(self, delay, reward):
        v, pi = bellman(self.offsets, self.t, delay, self.alpha, reward)
        d = flow(self.offsets, self.t, delay, self.alpha, pi)[self.s] * pi
        return Plan(v, pi, d)

    def H(self, edge):
        # Hessian diagonal by differentiating the source soft Bellman equation.
        rhs = np.zeros(self.n)
        rhs[self.s[edge]] = self.pi[edge]
        y = -(self.B @ self.inverse.solve(rhs))
        y[edge] += 1.0
        return self.d0 @ (y * y)

    def contrast(self, edges):
        eye = np.zeros((self.n, len(edges)))
        i = np.arange(len(edges))
        eye[self.s[edges], i] = 1
        eye[self.t[edges], i] -= 1
        return eye

    def extremes(self, edge, fitted=False):
        v = self.contrast([edge])[:, 0]
        lu, f, slack = (
            (self.fit_gram, self.fit_f, self.fit_slack) if fitted else (self.gram, self.f, self.slack)
        )
        z = self.alpha * (v @ f)
        radius = self.alpha * np.sqrt(max(slack, 0) * max(v @ lu.solve(v), 0))
        return z, radius

    def center(self, delay, edge, log, left, right, warm=None):
        # F(z)=optimal normalized return with reward log+z*e_edge. Equal endpoint
        # losses exactly when occupancy F'(z) equals the secant of F.
        def reward(z):
            r = log.copy()
            r[edge] += z
            return r

        if warm is None:
            warm = [
                bellman(self.offsets, self.t, delay, self.alpha, reward(z))[0] for z in (left, right)
            ]
        cache = {}

        def solve(z):
            if z not in cache:
                cache[z] = self.plan(delay, reward(z))
            return cache[z]

        if right - left < 1.0e-10:
            return solve((right + left) / 2), warm

        def balance(z):
            return (right - left) * solve(z).d[edge] - (warm[1] - warm[0])

        if balance(left) >= 0:
            return solve(left), warm
        if balance(right) <= 0:
            return solve(right), warm
        z = brentq(balance, left, right, xtol=1e-10)
        return solve(z), warm

    def single(self, edge, h):
        delay = self.delay.copy()
        delay[edge] += h
        center, radius = self.extremes(edge)
        endpoints = h * np.array([center - radius, center + radius])

        def policy(log, f):
            r = log.copy()
            r[edge] += self.alpha * h * (f[self.s[edge]] - f[self.t[edge]])
            return self.plan(delay, r)

        mm, values = self.center(delay, edge, self.log, *endpoints)
        fz, fr = self.extremes(edge, True)
        target, _ = self.center(delay, edge, self.fit_log, h * (fz - fr), h * (fz + fr))
        ref = policy(self.log, self.true_f)
        plans = dict(
            oracle=mm,
            population_ls=policy(self.log, self.f),
            population_bc=policy(self.log, np.zeros_like(self.f)),
            bc=policy(self.fit_log, np.zeros_like(self.fit_f)),
            ls=policy(self.fit_log, self.fit_f),
            anchor=policy(self.fit_log, self.anchor),
            target=target,
        )

        def losses(p):
            div = np.sum(xlogy(p.d, p.pi)) - p.d @ self.log
            return np.array(values) + div - p.d[edge] * endpoints

        baseline = losses(mm)
        if np.ptp(baseline) > 1e-8:
            raise ArithmeticError("Endpoint regrets failed to equalize")
        result = dict(
            edge=edge,
            start=self.s[edge] + 1,
            end=self.t[edge] + 1,
            h=h,
            K=0.5 * radius**2 * self.H(edge),
            stationary=self.rho[edge],
            frequency=self.counts[edge] / self.samples,
            betweenness=self.centrality[edge],
            slope=center,
            width=radius,
            certificate=np.ptp(baseline),
        )
        for method, p in plans.items():
            worst = max(losses(p))
            fixed = np.sum(xlogy(p.d, p.pi)) - p.d @ self.log
            fixed += ref.value - self.alpha * h * p.d[edge] * (
                self.true_f[self.s[edge]] - self.true_f[self.t[edge]]
            )
            if min(fixed, worst - max(baseline), worst - fixed) < -2.0e-8:
                raise ArithmeticError(f"Invalid rank-one regrets {method} {fixed} {worst}")
            result[method + "_worst"] = worst
            result[method + "_fixed"] = fixed
        return result

    def multi(self, edges, h, rng, directions):
        """Support of the image ellipsoid via a small eigenproblem.

        Sample directions on its boundary, including coordinate extremes. A
        finite search lower-bounds the worst case and does not certify a center.
        """
        delay = self.delay.copy()
        delay[edges] += h
        v = self.contrast(edges)
        C = v.T @ self.gram.solve(v)
        eig, U = np.linalg.eigh(C)
        root = (U * np.sqrt(np.maximum(0, eig) * self.slack)) @ U.T
        u = rng.normal(size=(directions, len(edges)))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        ext = root / np.maximum(1.0e-20, np.linalg.norm(root, axis=1, keepdims=True))
        points = self.alpha * h * ((v.T @ self.f) + np.vstack([u, ext, -ext]) @ root.T)
        points = np.vstack([points, self.alpha * h * (v.T @ self.true_f)])

        def eff(log, z):
            r = log.copy()
            r[edges] += z
            return r

        vals = np.array(
            [
                bellman(self.offsets, self.t, delay, self.alpha, eff(self.log, point))[0]
                for point in points
            ]
        )
        record = dict(h=h, n_edges=len(edges), edges=" ".join(map(str, edges)), probes=len(vals))
        for key, f in [("bc", np.zeros(self.n)), ("ls", self.fit_f), ("anchor", self.anchor)]:
            p = self.plan(delay, eff(self.fit_log, self.alpha * h * (v.T @ f)))
            loss = vals + np.sum(xlogy(p.d, p.pi)) - p.d @ self.log - points @ p.d[edges]
            record[key + "_sampled_worst"] = loss.max()
            record[key + "_fixed"] = loss[-1]
        return record


def run(folder, seed, city, cache, offline, visits, trials, groups, directions, levels):
    import time

    from .common import read_csv, save_json

    start = time.perf_counter()
    world = City(
        city, cache, seed, offline=offline, visits=visits, centrality=12 if trials < 100 else 64
    )
    s, t = world.s, world.t
    eligible = np.flatnonzero(s != t)
    rng = np.random.default_rng(seed_for(seed, "edges"))
    test = rng.choice(eligible, min(len(eligible), trials), replace=False)
    save_arrays(
        folder / "graph.npz",
        s=s,
        t=t,
        xy=world.xy,
        pi=world.pi,
        counts=world.counts,
        truth=world.reward,
        fitted=world.fit_pi,
        ls=world.fit_log + world.B @ world.fit_f,
        candidates=test,
        levels=levels,
        gamma=world.gamma,
        reset=world.reset,
        delay=world.delay,
    )
    save_json(
        folder / "city.json",
        dict(
            name=city,
            states=world.n,
            actions=len(s),
            samples=world.samples,
            budget=world.budget,
            slack=world.slack,
            fitted_slack=world.fit_slack,
            setup_seconds=time.perf_counter() - start,
        ),
    )
    parts = folder / "parts"
    started = time.perf_counter()
    merged = []
    for j in range(0, len(test), 10):
        path = parts / f"edges_{j:05d}.csv"
        if not path.is_file():
            rows = [world.single(int(edge), h) for edge in test[j : j + 10] for h in levels]
            save_csv(path, rows)
        merged.extend(read_csv(path))
        if j % 100 == 0:
            print(f"{city}   {min(j + 10, len(test))}/{len(test)} roads", flush=True)
    save_csv(folder / "roads.csv", merged)
    # Stress multiple roads, both random and connected by common neighborhoods.
    rows = []
    for j in range(groups):
        rng = np.random.default_rng(seed_for(seed, "group", j))
        width = min(6, len(eligible))
        first = rng.choice(eligible)
        kind = ["independent", "regional", "high_flow"][j % 3]
        if kind == "independent":
            edges = rng.choice(eligible, width, replace=False)
        elif kind == "regional":
            nodes = np.array([s[first], t[first]])
            for _ in range(8):
                near = eligible[np.isin(s[eligible], nodes) | np.isin(t[eligible], nodes)]
                if len(near) >= width:
                    break
                nodes = np.union1d(s[near], t[near])
            edges = rng.choice(near, min(len(near), width), replace=False)
        else:
            ranked = eligible[np.argsort(-world.rho[eligible])]
            edges = rng.choice(ranked[: max(width, len(eligible) // 10)], width, replace=False)
        path = parts / f"group_{j:05d}.csv"
        if not path.is_file():
            result = world.multi(edges, rng.uniform(0.12, 0.86), rng, directions)
            save_csv(path, [dict(kind=kind, index=j, **result)])
        rows.extend(read_csv(path))
    save_csv(folder / "groups.csv", rows)
    save_json(
        folder / "timing.json", dict(evaluation_seconds_this_attempt=time.perf_counter() - started)
    )
