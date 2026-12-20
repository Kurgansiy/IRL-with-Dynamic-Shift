"""Independent checks of the Newton planner and fixed-reward comparisons."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from check_newton import routing_newton
from shift.newton import newton_reward
from shift.tabular import Routing, logistic, logit, softplus


class TestNewtonReward(unittest.TestCase):
    def setUp(self):
        self.model = Routing()
        self.expert = self.model.optimum(self.model.truth(), 0.)
        self.rho = self.model.stationary(self.expert)
        self.P = self.model.kernel()
        self.D = (self.model.kernel(.5) - self.P) / .5
        self.ends = self.model.endpoints(self.expert)

    def solve(self, shift, **opts):
        return newton_reward(self.P, self.D, shift, self.expert, self.rho,
                             [1., 0., 0.], gamma=self.model.gamma, temp=self.model.temp,
                             budget=self.model.budget, **opts)

    def test_compatible_endpoints_and_exact_policy(self):
        for shift in (.4, -.1, .03, 0., -1.e-9):
            with self.subTest(shift=shift):
                fit = self.solve(shift)
                self.assertLess(fit.residuals[-1], 1.e-12)
                a, b = fit.endpoints
                assert_allclose(fit.reward, fit.weight * a + (1 - fit.weight) * b, atol=1.e-14)
                for reward in (a, b, fit.reward):
                    assert_allclose(self.model.optimum(reward, 0.), self.expert, atol=1.e-13)
                    self.assertLessEqual((self.rho * reward**2).sum(), self.model.budget**2 + 1.e-13)
                assert_allclose(self.model.optimum(fit.reward, shift), fit.policy,
                                atol=2.e-13, rtol=0.)
                if abs(shift) > 1.e-6:
                    expected = self.model.minimax(self.ends, shift)
                    assert_allclose(fit.policy, expected, rtol=0., atol=2.e-13)
                    for r in self.ends:
                        oracle = self.model.optimum(r, shift)
                        risk = self.model.regret(expected, oracle, shift)
                        assert_allclose(fit.dual, risk, rtol=0., atol=2.e-14)
                else:
                    # The double-precision secant can lose accuracy near zero.
                    assert_allclose(fit.dual, shift**2 * self.model.local_coefficient(self.expert),
                                    rtol=1.e-8, atol=1.e-30)

    def test_individual_steps_match_scalar_newton(self):
        for shift in (.1, -.25):
            ends = sorted(logit(self.model.optimum(r, shift)[0, 1]) for r in self.ends)
            target = (softplus(ends[1]) - softplus(ends[0])) / (ends[1] - ends[0])
            z = sum(ends) / 2
            for k in range(3):
                fit = self.solve(shift, steps=k, tolerance=0.)
                self.assertEqual(len(fit.residuals), k + 1)
                prob = logistic(z)
                assert_allclose(fit.policy[0, 1], prob, atol=1.e-14, rtol=0.)
                z += (target - prob) / (prob * (1 - prob))

    def test_sharp_exponents(self):
        # Leading coefficients from the Taylor recursion in Appendix B.
        p = self.expert[0, 1]
        mass = self.model.temp * self.model.occupancy(self.expert, 0.)[0].sum()
        a = abs(np.diff([logit(self.model.optimum(r, .5)[0, 1]) for r in self.ends])[0])
        c = -(1 - 2*p) * a**2 / 6
        for scaled in routing_newton()[-1][1:]:
            assert_allclose(float(scaled), mass * p * (1 - p) * a * abs(c),
                            atol=0., rtol=2.e-5)
            c = (1 - 2*p) * c**2 / 2

    def test_repeated_eigenvalue(self):
        P = np.zeros((4, 3, 4))
        P[0, :, 1:] = 1 / 3
        P[1:, :, 0] = 1.
        D = np.zeros_like(P)
        D[0, :, 1:] = np.eye(3) - 1/3
        expert = np.full((4, 3), 1 / 3)
        rho = np.array([.5, 1/6, 1/6, 1/6])[:, None] * expert
        with self.assertRaisesRegex(ValueError, "simple"):
            newton_reward(P, D, .05, expert, rho, [1., 0., 0., 0.],
                          gamma=.6, temp=.75, budget=.5)

    def test_fixed_truth_vs_adaptive_truth(self):
        # Two equally likely learned rewards. For each fixed truth the mean
        # reward improves expected regret. Adaptive truth sees the draw.
        center = np.mean(self.ends, axis=0)
        for shift in (.03, -.03):
            policies = [self.model.optimum(r, shift) for r in self.ends]
            risk = np.array([[self.model.regret(pi, truth, shift) for truth in policies]
                             for pi in policies])
            mean_policy = self.model.optimum(center, shift)
            mean_risk = [self.model.regret(mean_policy, truth, shift) for truth in policies]
            self.assertTrue(np.all(mean_risk < risk.mean(axis=0)))
            self.assertLess(risk.mean(axis=0).max(), risk.max(axis=1).mean())
