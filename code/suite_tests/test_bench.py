"""Independent checks on accelerated sampling, objectives and persistence."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.special import expit, rel_entr, softmax

from shift.online import online_ls
from shift.tabular import Routing
from suite import shaping, twins
from suite.common import checkpoint
from suite.coverage import limit_cdf, quantile, streaming
from suite.renewal import Loss, family, half
from suite.roads import City


class MarkovTests(unittest.TestCase):
    def test_exact_short_count_law(self):
        # Enumerate all paths in a tiny chain, marginalizing the last transition.
        # This is sensitive to the last unfinished cycle even at length three.
        from collections import defaultdict

        m = family(0, 27)
        m.reset = 0.73
        P = m.kernel()
        n = 5
        prob = defaultdict(float)

        def visit(t, state, seen, mass):
            for a, p in enumerate(m.pi[state]):
                row = seen.copy()
                row[state * 2 + a] += 1
                if t == 1:
                    prob[tuple(row)] += mass * p
                else:
                    for s1 in np.flatnonzero(P[state, a]):
                        visit(t - 1, s1, row, mass * p * P[state, a, s1])

        for s, w in enumerate(m.stationary(m.pi)):
            visit(n, s, [0] * 6, w)
        rng = np.random.default_rng(303)
        reps = 120000
        draws = m.sample_counts(n, reps, rng)
        keys, values = np.unique(draws.reshape(reps, -1), axis=0, return_counts=True)
        empirical = dict(zip(map(tuple, keys), values / reps))
        self.assertLessEqual(set(empirical), set(prob))
        self.assertAlmostEqual(sum(prob.values()), 1.0)
        self.assertLess(0.5 * sum(abs(p - empirical.get(key, 0.0)) for key, p in prob.items()), 0.018)

    def test_moments_against_direct_paths(self):
        rng = np.random.default_rng(400)
        reps = 30000
        m = family(8, 77)
        for n in [1, 9, 31]:
            states, actions = m.pi.shape
            s = rng.choice(states, size=reps, p=m.stationary(m.pi))
            direct = np.zeros((reps, states, actions), int)
            transitions = m.kernel().cumsum(-1)
            cdf = m.pi.cumsum(-1)
            for _ in range(n):
                a = (rng.random((reps, 1)) > cdf[s]).sum(-1)
                direct[np.arange(reps), s, a] += 1
                s = (rng.random((reps, 1)) > transitions[s, a]).sum(-1)
            fast = m.sample_counts(n, reps, rng)
            for fn in [lambda x: x, lambda x: x * x, lambda x: (x == 0).astype(float)]:
                a, b = fn(fast), fn(direct)
                se = np.sqrt((a.var(0) + b.var(0)) / reps)
                self.assertTrue((abs(a.mean(0) - b.mean(0)) <= 6 * se + 1e-12).all())
        counts = m.sample_counts(10**7, 8, rng)
        np.testing.assert_array_equal(counts.sum((1, 2)), 10**7)

    def test_routing_reference_and_fixed_truth_order(self):
        m = family(0, 12)
        r = Routing(m.gamma, m.temp, m.q, m.reset, m.budget)
        truth = m.geometry(m.pi)
        np.testing.assert_allclose(r.kernel(), m.kernel())
        np.testing.assert_allclose(r.recover(m.pi)["ls"], truth["ls"][0], atol=1e-12)
        policies = half(m.sample_counts(128, 50, np.random.default_rng(14)))
        fit = m.geometry(policies)
        for h in (-0.25, 0.16):
            obj = Loss(m, truth, policies, h)
            odds = fit["logit"] + h * fit["slope"]
            losses = obj(odds)
            ends = r.endpoints(m.pi)
            if h < 0:
                ends = ends[::-1]
            exact = r.minimax(ends, h)
            targets = [r.optimum(rew, h) for rew in ends]
            for j, reward in enumerate(fit["ls"]):
                pi = r.optimum(reward, h)
                self.assertAlmostEqual(pi[0, 1], expit(odds[j]))
                expected = [r.regret(pi, target, h) - r.regret(exact, target, h) for target in targets]
                np.testing.assert_allclose(losses[j], expected, atol=1.0e-12)
            self.assertLess(losses.mean(0).max(), losses.max(1).mean())

    def test_multiple_actions_dense_bellman(self):
        m = family(8, 31)
        truth = m.geometry(m.pi)
        fit = half(m.sample_counts(130, 5, np.random.default_rng(2)))
        geo = m.geometry(fit)
        h = -0.18
        policy = shaping.plan(m.kernel(h), geo["ls"], m.gamma, m.temp)
        np.testing.assert_allclose(
            policy[:, 0, m.split :].sum(1), expit(geo["logit"] + h * geo["slope"]), atol=1.0e-10
        )
        obj = Loss(m, truth, fit, h)
        losses = obj(geo["logit"] + h * geo["slope"])
        P = m.kernel(h)
        for i, pi in enumerate(policy):
            transition = np.einsum("sa,sat->st", pi, P)
            d = (1 - m.gamma) * np.linalg.inv(np.eye(len(P)) - m.gamma * transition)[0]
            for j, z in enumerate(obj.ends):
                target = m.pi.copy()
                row = target[0].reshape(2, -1)
                row *= softmax([0.0, z])[:, None] / row.sum(1, keepdims=True)
                loss = m.temp * d @ rel_entr(pi, target).sum(1) - obj.oracle
                self.assertAlmostEqual(loss, losses[i, j], places=10)

    def test_stream_matches_python_reference(self):
        m = family(4, 101)
        P = m.kernel()
        n, a = m.pi.shape
        B = (np.eye(n)[:, None] - m.gamma * P).reshape(-1, n)
        path = np.random.default_rng(44).integers(n * a, size=800)
        ref = online_ls(P, [divmod(x, a) for x in path], gamma=m.gamma, temp=m.temp, floor=0.001)
        t = np.arange(len(path)) + 64
        reward = streaming(path, B, m.temp, 0.001, 2 / t**0.75, 1 / t**0.82)
        np.testing.assert_allclose(ref.reward.ravel(), reward, atol=1.0e-12)

    def test_joint_quantile_uses_one_normal(self):
        ts, beta, sigma = np.array([0.5, 1, 1.25]), 0.7, 0.2
        z = np.random.default_rng(12).normal(size=(100000, 1))
        q = quantile(0.95, ts, beta, sigma)
        self.assertAlmostEqual(float(limit_cdf(q, ts, beta, sigma)), 0.95, places=10)
        self.assertAlmostEqual(
            (np.max(ts * np.abs(ts**2 * beta - sigma * z), 1) <= q).mean(), 0.95, delta=0.003
        )


class TransferTests(unittest.TestCase):
    def test_rank_two_after_subtraction_and_whitening(self):
        from suite.common import seed_for
        from suite.solvers import compare

        rng = np.random.default_rng(seed_for(2027, "dense", 0))
        P, Q = rng.dirichlet(np.full(3, 0.8), size=(2, 3, 4))
        pi = rng.dirichlet(np.full(4, 2.0), size=3)
        row, fw = compare(P, Q - P, pi, 0.003, 0.9, 0.8, 1.6, steps=16, angles=1024)
        self.assertEqual(fw.rank, 2)
        self.assertLessEqual(row["lower"], row["upper"] + 1.0e-12)
        self.assertLess(row["newton5_residual"], 1.0e-10)

    def test_twins(self):
        m, first, second = twins.example()
        np.testing.assert_allclose(m.optimum(first, 0), m.optimum(second, 0))
        self.assertAlmostEqual(m.optimum(first, -1.8)[0, 1], 0.9)
        self.assertAlmostEqual(m.optimum(second, -1.8)[0, 1], 0.1)

    def test_projection_invariance(self):
        m = family(5, 21)
        n = len(m.pi)
        B = (np.eye(n)[:, None, :] - m.gamma * m.kernel()).reshape(-1, n)
        rho = (m.stationary(m.pi)[:, None] * m.pi).ravel()
        rewards = (m.temp * np.log(m.pi)).ravel() + np.random.default_rng(9).normal(size=(4, n)) @ B.T
        projected = shaping.canonical(rewards, B, rho)
        np.testing.assert_allclose(
            projected, np.broadcast_to(m.geometry(m.pi)["ls"].ravel(), rewards.shape), atol=1.0e-12
        )

    def test_single_road_against_dense_reset_model(self):
        city = City("toy", None, 42, visits=20)
        edge, h = 5, 0.25
        result = city.single(edge, h)
        self.assertLess(result["certificate"], 1e-8)
        delay = city.delay.copy()
        delay[edge] += h
        P = np.full((city.edges, city.n), city.reset / city.n)
        i = np.arange(city.edges)
        P[i, city.s] += (1 - city.reset) * delay
        P[i, city.t] += (1 - city.reset) * (1 - delay)
        P = P.reshape(city.n, 3, city.n)
        rewards = np.stack([city.reward, city.fit_log + city.B @ city.fit_f])
        pi = shaping.plan(P, rewards, city.gamma, 1.0)
        d = shaping.occupancy(P, pi, city.gamma)
        expected = (d[1] * np.log(pi[1] / pi[0])).sum()
        self.assertAlmostEqual(expected, result["ls_fixed"], places=10)
        small = city.single(edge, 0.0001)
        self.assertAlmostEqual(small["oracle_worst"] / 0.0001**2 / small["K"], 1.0, delta=0.005)

    def test_interrupted_unit_retries_and_guards_settings(self):
        with tempfile.TemporaryDirectory() as name:
            p = Path(name)

            def crash(folder):
                raise RuntimeError("interrupted")

            with self.assertRaises(RuntimeError):
                checkpoint(p, {"key": 1}, crash)
            self.assertFalse((p / "complete.json").exists())
            checkpoint(p, {"key": 1}, lambda _: None)
            self.assertEqual(checkpoint(p, {"key": 1}, crash), "reused")
            with self.assertRaises(ValueError):
                checkpoint(p, {"key": 2}, crash)
