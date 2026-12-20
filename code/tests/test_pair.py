"""Numerical check of the two least favorable rewards in Theorem 4.4."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from shift.minimax import _source_geometry
from shift.newton import _geometry, _pair, _tilt, newton_reward


class TestLeastFavorablePair(unittest.TestCase):
    def setUp(self):
        self.gamma = 0.68
        self.nu = np.array([0.6, 0.3, 0.1])
        self.P = np.full((6, 3), 1 / 3)
        steering = np.array([[1., -1., 0.], [.3, .7, -1.], [-.4, -.1, .5]])
        self.D = np.stack([steering, -steering], axis=1).reshape(6, 3)
        self.E = np.repeat(np.eye(3), 2, axis=0)

        # Uniform source transitions make the LS projection conditional centering.
        pi = np.array([.65, .35, .77, .23, .30, .70])
        avg = self.E.T * pi
        self.center = np.log(pi) - self.E @ (avg @ np.log(pi))
        self.expert = pi.reshape(3, 2)
        self.budget = np.sqrt(.45**2 + (pi / 3) @ self.center**2)
        B = self.E - self.gamma * self.P
        eig, basis = np.linalg.eigh(B.T @ np.diag(pi / 3) @ B)
        Y = .45 * self.gamma * self.D @ ((basis / np.sqrt(eig)) @ basis.T)
        mu = (1 - self.gamma) * self.nu + self.gamma / 3
        residual = np.eye(6) - B @ np.linalg.solve(avg @ B, avg)
        H = residual.T @ np.diag((self.E @ mu) * pi) @ residual
        vals, axes = np.linalg.eigh(Y.T @ H @ Y)
        self.assertLess(abs(vals[0]), 1e-12)
        self.assertGreater(vals[1], 1e-4)
        self.assertGreater(vals[2] - vals[1], 1e-4)
        # The third coordinate is null. The two remaining axes parameterize a disk.
        self.Y = Y @ axes[:, [2, 1]]

    def solve(self, shift, points):
        """Batched soft optimal returns and discounted occupancies for the disk."""
        kernel = self.P + shift * self.D
        rewards = self.center + shift * (points @ self.Y.T)
        value = np.zeros((len(points), 3))
        for _ in range(115):
            scores = rewards + self.gamma * value @ kernel.T
            value = np.logaddexp(scores[:, ::2], scores[:, 1::2])
        policy = np.exp(scores - value @ self.E.T)
        transition = (self.E.T * policy[:, None, :]) @ kernel
        adjoint = np.eye(3) - self.gamma * transition.transpose(0, 2, 1)
        rhs = np.broadcast_to((1 - self.gamma) * self.nu, value.shape)
        mu = np.linalg.solve(adjoint, rhs[..., None])[..., 0]
        return (1 - self.gamma) * value @ self.nu, (mu @ self.E.T) * policy

    def certificate(self, shift, params):
        angles, weight = params[:2], params[2]
        ends = np.column_stack([np.cos(angles), np.sin(angles)])
        mean = weight * ends[0] + (1 - weight) * ends[1]
        values, occ = self.solve(shift, np.vstack([ends, mean]))
        losses = values[:2] - values[2] - shift * (ends - mean) @ self.Y.T @ occ[2]
        tangent = np.column_stack([-np.sin(angles), np.cos(angles)])
        gradients = np.sum(((occ[:2] - occ[2]) @ self.Y) * tangent, axis=1)
        equations = np.r_[gradients / shift, (losses[0] - losses[1]) / shift**2]
        return equations, losses, mean, values[2], occ[2]

    def test_chart_derivatives_away_from_the_poles(self):
        # Use non-unit temperature and nonzero coordinates in both tangent planes.
        shift, temp = -.07, .73
        D = self.D.reshape(3, 2, 3)
        P = self.P.reshape(3, 2, 3)
        Q = P + shift * D
        *_, potential, root = _source_geometry(
            P, Q, self.expert, self.expert / 3, self.nu, self.gamma, temp, self.budget)
        Y = self.gamma * self.D @ root
        _, _, gram = _geometry(P, self.expert, self.nu, Y, self.gamma, temp)
        _, axes = np.linalg.eigh(gram)

        def plan(u):
            direction = self.gamma * (D @ (potential + root @ u))
            pi, tilt = _tilt(Q, self.expert, direction, self.gamma, temp, shift, 1.e-14)
            return pi, tilt, *_geometry(Q, pi, self.nu, Y, self.gamma, temp)

        def evaluate(q):
            grad, hess, dual, *_ = _pair(q, axes[:, -1], axes[:, :-1], plan,
                                        Q, Y, self.gamma, temp, shift)
            return np.r_[dual / shift**2, grad], np.vstack([grad, hess])

        q = np.array([.02, -.12, .09, .04, -.06])
        eps = 1.e-5
        numeric = np.column_stack([
            (evaluate(q + step)[0] - evaluate(q - step)[0]) / (2 * eps)
            for step in eps * np.eye(len(q))
        ])
        assert_allclose(evaluate(q)[1], numeric, atol=2.e-9, rtol=1.e-8)

    def test_two_maxima_on_a_rank_two_disk(self):
        angles = np.linspace(0, 2 * np.pi, 4096, endpoint=False)
        grid = np.column_stack([np.cos(angles), np.sin(angles)])
        for shift in (.08, -.05, .022):
            with self.subTest(shift=shift):
                # Newton iteration starts at the limiting eigenpair and equal weights.
                x = np.array([0., np.pi, .5])
                eps = 1.e-4
                for _ in range(6):
                    jac = np.column_stack([
                        (self.certificate(shift, x + step)[0]
                         - self.certificate(shift, x - step)[0]) / (2 * eps)
                        for step in eps * np.eye(3)
                    ])
                    x -= np.linalg.solve(jac, self.certificate(shift, x)[0])
                residual, losses, mean, value, occ = self.certificate(shift, x)
                assert_allclose(residual, 0., atol=1e-9)
                self.assertTrue(.25 < x[2] < .75)
                assert_allclose(losses[0], losses[1], rtol=0., atol=1.e-12)
                # Independent grid search checks both peaks of the convex loss on the disk.
                values, _ = self.solve(shift, grid)
                risk = values - value - shift * (grid - mean) @ self.Y.T @ occ
                peaks = (risk > np.roll(risk, 1)) & (risk > np.roll(risk, -1))
                self.assertEqual(np.count_nonzero(peaks), 2)
                self.assertLessEqual(risk.max(), losses[0] + 1.e-12)
                assert_allclose(risk[peaks], losses[0], rtol=0., atol=1.e-8)

                # The solver uses all three coordinates, including the null direction.
                fit = newton_reward(
                    self.P.reshape(3, 2, 3), self.D.reshape(3, 2, 3), shift,
                    self.expert, self.expert / 3, self.nu, gamma=self.gamma,
                    temp=1., budget=self.budget, steps=4)
                d = occ.reshape(3, 2)
                assert_allclose(fit.policy, d / d.sum(axis=1, keepdims=True), atol=1.e-11,
                                rtol=0.)
                assert_allclose(fit.dual, losses[0], rtol=0., atol=1.e-12)
                self.assertLess(fit.residuals[-1], 1.e-11)
                self.assertLess(fit.residuals[1], fit.residuals[0] * .01)
