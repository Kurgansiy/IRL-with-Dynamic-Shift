"""Use independent Bellman, quadrature and primal-dual checks on exact solutions."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from check_cubic import routing_rows
from shift.compact import Compact, log_moments
from shift.experiment import Evaluation, sampling, summarize, transfer
from shift.gaussian import LinearGaussian
from shift.tabular import Routing, logit

MODELS = (Routing(), Compact(), LinearGaussian())


class TestTransfer(unittest.TestCase):
    def test_compatibility_and_log_invariance(self):
        for m in MODELS:
            pi = m.optimum(m.truth(), 0)
            for reward in (*m.recover(pi).values(), *m.endpoints(pi)):
                self.assertAlmostEqual(m.regret(m.optimum(reward, 0), pi, 0), 0., places=12)
            for d in (-0.5, 0., 0.4):
                self.assertAlmostEqual(m.regret(transfer(m, pi, d)["log"], pi, d), 0., places=12)

    def test_primal_dual_certificate_and_value_differences(self):
        for m in MODELS:
            pi = m.optimum(m.truth(), 0)
            fit = m.fit(m.sample(pi, 300, np.random.default_rng(17)))
            for d in (-0.5, 0., 0.001, 0.4):
                t = Evaluation(m, pi, d)
                losses = [t.loss(t.minimax, q) for q in t.oracles]
                assert_allclose(losses[0], losses[1], atol=2e-12)
                for candidate in [t.minimax, *transfer(m, fit, d).values()]:
                    for r in (m.truth(), *t.endpoints):
                        optimum = m.optimum(r, d)
                        diff = m.value(optimum, r, d) - m.value(candidate, r, d)
                        self.assertAlmostEqual(diff, t.loss(candidate, optimum), places=11)
                    self.assertGreaterEqual(t.score(candidate)["excess"], -2e-12)
                # Convexity ensures the worst reward is at an endpoint.
                for w in np.linspace(0., 1., 21):
                    reward = t.endpoints[0]*(1-w) + t.endpoints[1]*w
                    self.assertLessEqual(t.loss(t.minimax, m.optimum(reward, d)),
                                         t.radius + 2e-12)

    def test_fixed_reward_and_counterexample(self):
        for m in MODELS:
            pi = m.optimum(m.truth(), 0)
            t = Evaluation(m, pi, 0.4)
            methods = transfer(m, pi, t.shift)
            ls, bc = [t.score(methods[k]) for k in ("ls", "log")]
            self.assertLess(ls["fixed"], bc["fixed"])
            self.assertLess(ls["worst"], bc["worst"])
            self.assertLess(bc["log_control"], ls["log_control"])
            self.assertLess(bc["right"], ls["right"])

    def test_small_shift(self):
        for m in MODELS:
            pi = m.optimum(m.truth(), 0)
            results = []
            for d in (0.005, 0.01):
                t = Evaluation(m, pi, d)
                score = t.score(transfer(m, pi, d)["ls"])
                results.append([score["worst"], score["excess"]])
            assert_allclose(np.divide(results[1], results[0]), [4, 8], rtol=0.03)

    def test_pairs_and_reproducibility(self):
        for m in MODELS:
            t = Evaluation(m, m.optimum(m.truth(), 0.), 0.4)
            rows = sampling(t, [128, 512], 3, 100)
            self.assertEqual(rows, sampling(t, [128, 512], 3, 100))
            by_method = {r["method"]: r["mean"] for r in summarize(rows)
                         if r["metric"] == "fixed" and r["n"] == 512}
            self.assertAlmostEqual(by_method["log_minus_ls"], by_method["log"]-by_method["ls"])


class TestRouting(unittest.TestCase):
    def test_independent_bellman_iteration(self):
        m = Routing()
        pi = m.optimum(m.truth(), 0)
        for d in (-0.4, 0.4):
            for r in (m.truth(), *m.endpoints(pi)):
                v = np.zeros(3)
                for _ in range(350):
                    q = r + m.gamma*m.kernel(d) @ v
                    v = m.temp*np.logaddexp.reduce(q/m.temp, axis=1)
                oracle = m.optimum(r, d)
                assert_allclose(np.exp((q-v[:, None])/m.temp), oracle, atol=2e-13)
                self.assertAlmostEqual((1-m.gamma)*v[0], m.value(oracle, r, d), places=12)

    def test_bellman_local_constant(self):
        m = Routing()
        pi = m.optimum(m.truth(), 0)
        small = 1.e-3
        ratios = [Evaluation(m, pi, d).radius/d**2 for d in (-small, small)]
        assert_allclose(np.mean(ratios), m.local_coefficient(pi), rtol=1e-6)

    def test_cubic_excess_and_correction(self):
        m = Routing()
        expert = m.optimum(m.truth(), 0.)
        center = m.recover(expert)["ls"]
        low, high = m.endpoints(expert)
        # The difference of endpoint logits at shift 1/2 is the half-width per unit shift.
        a = logit(m.optimum(high, .5)[0, 1]) - logit(m.optimum(low, .5)[0, 1])
        scale = (1 - 2 * expert[0, 1]) * a / 6
        cubic, rows = routing_rows()
        h, raw, corrected, fixed = map(float, rows[0])
        one_reward = center.copy()
        one_reward[0] += .75 * h**2 * m.temp * scale * a * np.array([-.5, .5])
        costs = []
        for d in (h, -h, h/2, -h/2):
            t = Evaluation(m, expert, d)
            costs.append(t.score(m.optimum(one_reward, d))["excess"])
            adjusted = center + d * scale * (high - center)
            assert_allclose(m.optimum(adjusted, 0.), expert, atol=1.e-13, rtol=0)
            if d == h:
                assert_allclose(t.score(m.optimum(center, d))["excess"], raw*h**3, atol=5.e-15)
                assert_allclose(t.score(m.optimum(adjusted, d))["excess"],
                                corrected*h**4, atol=5.e-15)
        assert_allclose(max(costs), fixed*h**3, atol=5.e-15)
        assert_allclose(float(rows[-1][1]), float(cubic), rtol=2.e-5)
        assert_allclose(float(rows[-1][3]), float(cubic)/4, rtol=1.e-4)

    def test_ball_and_orthogonality(self):
        m = Routing()
        pi = m.optimum(m.truth(), 0)
        rho, B, _, _ = m.geometry(pi)
        assert_allclose(B.T @ (rho*m.recover(pi)["ls"].ravel()), 0., atol=1e-13)
        for r in m.endpoints(pi):
            self.assertAlmostEqual(rho @ r.ravel()**2, m.budget**2)
        for r in (m.truth(), np.log(pi)):
            centered = r.ravel() - rho @ r.ravel()
            self.assertLess(rho @ centered**2, m.budget**2)


class TestCompact(unittest.TestCase):
    def test_analytic_log_moments(self):
        x, w = np.polynomial.legendre.leggauss(128)
        for d in (0, 1.e-8, 0.07, -0.18, 0.96):
            expected = [(w/2) @ (x**k*np.log1p(d*x)) for k in range(3)]
            assert_allclose(log_moments(1., d), expected, atol=1e-13)

    def test_quadrature_and_bellman(self):
        m, shift = Compact(), 0.4
        x, w = np.polynomial.legendre.leggauss(80)
        w /= 2
        expert = m.optimum(m.truth(), 0.)
        steering, a, b = expert
        service = a + b*x
        entropy = -service*np.log(service) - (1-service)*np.log1p(-service)
        hub_entropy = -steering*np.log(steering) - (1-steering)*np.log1p(-steering)
        candidate = np.array([0.48, 0.58, -0.17])
        recovered = m.recover(expert)
        for reward in (m.truth(), *m.endpoints(expert), *recovered.values()):
            c, t, h, ell = reward[3:]
            offset = c + t*x + h*entropy - ell*np.log1p(-service)
            if np.array_equal(reward, recovered["ls"]):
                assert_allclose(offset, entropy + hub_entropy, atol=1e-14)
            if np.array_equal(reward, recovered["anchor"]):
                ref_reward = np.log1p(-steering) + np.log1p(-service) + offset
                assert_allclose(ref_reward, 0., atol=1e-14)
            fitted = m.optimum(reward, shift)
            weights = np.array([1-steering, steering]) * np.exp(
                m.gamma*shift*np.array([-1, 1]) * (w @ (x*offset)))
            self.assertAlmostEqual(fitted[0], weights[1]/weights.sum(), places=12)
            p, f, g = candidate
            v = f + g*x
            expected = (offset - p*np.log(p/steering) - (1-p)*np.log((1-p)/(1-steering))
                        - v*np.log(v/service) - (1-v)*np.log((1-v)/(1-service)))
            value = w @ ((1+m.gamma*shift*(2*p-1)*x)*expected)
            self.assertAlmostEqual(value, m.value(candidate, reward, shift), places=12)
        for offset in (-0.4*x, np.zeros_like(x)):
            diff = offset - entropy
            self.assertLess(w @ (diff-w@diff)**2, m.radius**2)


class TestGaussian(unittest.TestCase):
    def test_gaussian_projection(self):
        m = LinearGaussian()
        pi = m.optimum(m.truth(), 0)
        tau2 = m.stationary_variance(pi)
        cov = np.array([[tau2, pi.gain*tau2],
                        [pi.gain*tau2, pi.gain**2*tau2 + pi.variance]])
        ls = m.recover(pi)["ls"]
        _, direction, _, _ = m.geometry(pi)
        # Cov(z'Qz, z'Dz) by Isserlis' identity.
        self.assertAlmostEqual(np.trace(ls.Q @ cov) + ls.constant, 0.)
        self.assertAlmostEqual(2*np.trace(ls.Q @ cov @ direction.Q @ cov), 0.)
        for r in m.endpoints(pi):
            self.assertAlmostEqual(2*np.trace(r.Q @ cov @ r.Q @ cov), m.budget**2)
        for r in (m.truth(), m.recover(pi)["log"]):
            self.assertLess(2*np.trace(r.Q @ cov @ r.Q @ cov), m.budget**2)

    def test_bellman_values(self):
        m = LinearGaussian()
        pi = m.optimum(m.truth(), 0)
        for d in (-0.4, 0., 0.4):
            for r in (m.truth(), *m.endpoints(pi), *m.recover(pi).values()):
                p, oracle = m.riccati(r, d)
                # Integrate the exponentiated quadratic analytically at x=0.
                v = r.constant + m.gamma*p*m.noise_sd**2
                v += m.temp/2 * np.log(2*np.pi*oracle.variance)
                self.assertAlmostEqual(v+(1-m.gamma)*p, m.value(oracle, r, d), places=12)
