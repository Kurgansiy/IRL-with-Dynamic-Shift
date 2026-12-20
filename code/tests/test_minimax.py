"""Independent checks of the dual bounds, chosen reward and finite grid."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from shift.minimax import minimax_reward
from shift.tabular import Routing


class TestMinimaxReward(unittest.TestCase):
    def test_routing_against_exact_solution(self):
        model = Routing()
        expert = model.optimum(model.truth(), 0.)
        rho = model.stationary(expert)
        ends = model.endpoints(expert)
        for shift in (.4, -.65):
            with self.subTest(shift=shift):
                result = minimax_reward(
                    model.kernel(), model.kernel(shift), expert, rho, [1., 0., 0.],
                    gamma=model.gamma, temp=model.temp, budget=model.budget, steps=512)
                self.assertEqual((result.rank, result.directions), (1, 2))
                optima = [model.optimum(r, shift) for r in ends]

                def worst(policy):
                    return max(model.regret(policy, p, shift) for p in optima)

                value = worst(model.minimax(ends, shift))
                risk = worst(model.optimum(result.reward, shift))
                self.assertLessEqual(result.lower.max(), value + 1e-11)
                self.assertGreaterEqual(risk, value - 1e-11)
                self.assertLessEqual(risk - value, result.certificate + 1e-11)
                self.assertLess(result.certificate, 1e-6)
                for reward in (result.reward, result.last_reward):
                    assert_allclose(model.optimum(reward, 0.), expert, atol=1e-12)
                    self.assertLessEqual((rho * reward**2).sum(), model.budget**2 + 1e-12)

    def test_rank_two_against_dense_circle(self):
        # Three outlets return immediately to the hub. In Q action a picks outlet a.
        P = np.zeros((4, 3, 4))
        P[0, :, 1:] = 1 / 3
        P[1:, :, 0] = 1.
        Q = P.copy()
        Q[0, :, 1:] = np.eye(3)
        gamma, temp, budget = .6, .75, .5
        expert = np.full((4, 3), 1 / 3)
        rho = np.array([.5, 1/6, 1/6, 1/6])[:, None] * expert
        result = minimax_reward(P, Q, expert, rho, [1., 0., 0., 0.], gamma=gamma,
                                temp=temp, budget=budget, steps=256)
        self.assertEqual(result.rank, 2)
        self.assertLessEqual(result.directions, 4 * (1 + int(np.ceil(np.sqrt(257)))))
        # On the zero-sum outlet plane, G equals I/6. The hub is visited at
        # even times only. Evaluate policies without the solver's basis or planner.
        plane = np.linalg.qr(np.array([[1., 1.], [-1., 1.], [0., -2.]]))[0]
        angles = np.arange(16384) * (2 * np.pi / 16384)
        contrasts = budget * np.sqrt(6) * np.stack([np.cos(angles), np.sin(angles)], 1) @ plane.T
        scores = gamma * contrasts / temp
        log_p = scores - np.logaddexp.reduce(scores, axis=1, keepdims=True)

        def worst(logits):
            log_q = logits - np.logaddexp.reduce(logits)
            return temp * ((log_q - log_p) @ np.exp(log_q)).max() / (1 + gamma)

        # The uniform hub policy is minimax by permutation symmetry and convexity.
        value = worst(np.zeros(3))
        reward = result.reward
        assert_allclose(reward, np.repeat(reward[:, :1], 3, axis=1), atol=1e-12)
        risk = worst((reward[0] + gamma * reward[1:, 0]) / temp)
        self.assertLessEqual(result.lower.max(), value + 1e-8)
        self.assertLessEqual(risk - result.lower[result.best_step], result.certificate + 1e-9)
        self.assertLess(result.certificate, .01)

    def test_unreachable_actions_and_zero_shift(self):
        P = np.full((2, 2, 2), .5)
        Q = np.array([[[1., 0.], [1., 0.]], [[1., 0.], [0., 1.]]])
        expert = np.array([[.3, .7], [.8, .2]])
        # The only action-dependent target transition is at an unreachable state.
        for target in (Q, P):
            result = minimax_reward(P, target, expert, expert / 2, [1., 0.],
                                    gamma=.8, temp=1., budget=1., steps=3)
            self.assertEqual(result.rank, 0)
            self.assertEqual(result.certificate, 0.)
            assert_allclose(result.reward, result.last_reward)
