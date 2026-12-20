"""Independent checks for Section 5. All random seeds are fixed."""

from math import log, sqrt
import unittest

import numpy as np
from numpy.testing import assert_allclose

from check_online import routing_constants
from shift.online import adaptive_constant, critical_ratio, folded, online_ls, smooth_log
from shift.tabular import Routing


class TestOnline(unittest.TestCase):
    def test_one_pass_and_post_update_average(self):
        env = Routing()
        pi = env.optimum(env.truth(), 0.)
        pairs = env.sample(pi, 237, np.random.default_rng(1234))
        P = env.kernel()
        B = (np.eye(3)[:, None] - env.gamma * P).reshape(6, 3)
        q = np.full((3, 2), .5)
        u, f = np.zeros(6), np.zeros(3)
        us, fs = [], []
        for k, (s, i) in enumerate(pairs):
            x = 2*s + i
            ell = .7 * log(q[s, i])
            u = u + .8 / (k+14)**.85 * (ell - u[x]) * np.eye(6)[x]
            f = f - .8 / (k+14)**.85 * (B[x] @ f + ell) * B[x]
            q[s] += 1.9 / (k+14)**.72 * (np.eye(2)[i] - q[s])
            us.append(u)
            fs.append(f)
        fit = online_ls(P, iter(pairs), gamma=env.gamma, temp=.7, floor=1.e-12,
                        fast=1.9, slow=.8, offset=14, a=.72, b=.85)
        self.assertEqual(fit.count, len(pairs))
        assert_allclose(fit.fast_policy, q, atol=1.e-13, rtol=0.)
        assert_allclose(fit.mean_log_reward.ravel(), np.mean(us, axis=0), atol=1.e-14)
        assert_allclose(fit.mean_potential, np.mean(fs, axis=0), atol=1.e-14)
        assert_allclose(fit.reward.ravel(), np.mean(us, axis=0) + B @ np.mean(fs, axis=0),
                        atol=1.e-13, rtol=0.)

    def test_smooth_extension_and_unvisited_states(self):
        floor, h = .1, 1.e-5
        obs = np.array([smooth_log(floor + i*h, floor) for i in range(-2, 3)])
        assert_allclose((obs[3] - obs[1]) / (2*h), 1/floor, rtol=1.e-7)
        assert_allclose((obs[3] - 2*obs[2] + obs[1]) / h**2, -1/floor**2, rtol=1.e-4)
        env = Routing()
        opts = dict(gamma=env.gamma, temp=1., floor=.01)
        fit = online_ls(env.kernel(), [(0, 0), (0, 1)], fast=1., offset=1, **opts)
        self.assertTrue(np.isfinite(fit.reward).all())
        assert_allclose(fit.fast_policy[1:], .5)
        with self.assertRaises(ValueError):
            online_ls(env.kernel(), [], **opts)
        with self.assertRaises(ValueError):
            online_ls(env.kernel(), [(0, 0)], a=.9, b=.8, **opts)

    def test_effective_information(self):
        # Compute the complete Hessian and the covariance of the policy score.
        # Neither the secant nor the scalar routing formula enters these checks.
        model = Routing()
        theta = model.optimum(model.truth(), 0.)
        p = theta.ravel()
        rho, B, G, _ = model.geometry(theta)
        d = model.occupancy(theta, 0.).ravel()
        Pi = np.repeat(np.eye(3), 2, axis=1) * p
        M = np.eye(6) - B @ np.linalg.solve(Pi @ B, Pi)
        H = M.T @ (d[:, None] * M) / model.temp
        D = (model.kernel(.5) - model.kernel()).reshape(6, 3) / .5
        slack = model.budget**2 - rho @ model.recover(theta)["ls"].ravel()**2
        L = np.linalg.cholesky(G)
        Y = model.gamma * np.sqrt(slack) * np.linalg.solve(L, D.T).T
        _, axes = np.linalg.eigh(Y.T @ H @ Y)
        ell = H @ Y @ axes[:, -1]
        mu = rho.reshape(3, 2).sum(1)
        mask = np.repeat(np.repeat(np.eye(3), 2, axis=1), 2, axis=0)
        scores = model.temp * (np.diag(1/rho) - mask / np.repeat(mu, 2))
        cov = scores.T @ (rho[:, None] * scores)
        V, sigma, _ = routing_constants()
        assert_allclose(.5 * np.trace(H @ cov), V, atol=1.e-13, rtol=0.)
        assert_allclose(np.sqrt(ell @ cov @ ell), sigma, atol=1.e-13, rtol=0.)
        assert_allclose(H @ B, 0., atol=1.e-14)

    def test_threshold_and_minimax_values(self):
        # Direct discretization of both players, independent of the peak equations.
        x = np.linspace(0., 1., 3201)
        z = np.linspace(.0001, 4., 40000)
        f = np.array([folded(y) for y in z])
        assert_allclose(critical_ratio(), (z/(1 - folded(0.)**2/f**2)).min(), atol=1.e-8,
                        rtol=0.)
        for r in (0., 1., 1.87, 1.9, 4., 9.):
            d, value = adaptive_constant(r)
            grid = np.linspace(0., r, 1501)
            # Dense interpolation of E|Z+x|, avoiding any optimization formula.
            y = np.linspace(0., max(1., r), 50001)
            cost = np.array([folded(v) for v in y])
            def worst(u):
                return np.max(x * np.interp(abs(r*x*x - u), y, cost))
            assert_allclose(worst(d), value, rtol=0., atol=1.e-6)
            self.assertGreaterEqual(min(map(worst, grid)) + 1.e-6, value)
            if r <= 1.87:
                assert_allclose(d, r)
                assert_allclose(value, sqrt(2/np.pi))
            else:
                self.assertGreater(value, sqrt(2/np.pi))
                self.assertLess(d, r)
        assert_allclose(adaptive_constant(1000.), (750., 250.), atol=1.e-10)
