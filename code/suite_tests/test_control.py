"""Optional backend checks. No downloads or rendering required."""

import unittest
from importlib.util import find_spec

import numpy as np

INSTALLED = all(
    find_spec(pkg) is not None
    for pkg in ["gymnasium", "gymnasium_robotics", "mujoco", "torch", "stable_baselines3"]
)


@unittest.skipUnless(INSTALLED, "Install requirements-control.txt for physics tests")
class SimulatorTests(unittest.TestCase):
    def test_replay_full_source_state(self):
        from suite.worlds import SHIFTS, World

        for name in SHIFTS:
            with self.subTest(name=name):
                src, replay = World(name), World(name)
                self.addCleanup(src.close)
                self.addCleanup(replay.close)
                obs, _ = src.reset(seed=59)
                replay.reset(seed=98)
                rng = np.random.default_rng(811)
                for _ in range(15):
                    a = rng.uniform(-0.5, 0.5, size=src.action_space.shape).astype(np.float32)
                    y, r, done, trunc, _ = src.step(a)
                    pred, score, terminal = replay.at(obs, a)
                    np.testing.assert_allclose(pred, y, rtol=2e-5, atol=3e-5)
                    self.assertAlmostEqual(score, r, delta=5e-5)
                    self.assertEqual(terminal, done)
                    obs = src.reset()[0] if done or trunc else y

    def test_reward_stays_frozen_across_targets(self):
        from suite.worlds import RewardEnv, World

        def scorer(s, a, y, done):
            return float(y[-1])

        first = RewardEnv(World("pendulum"), scorer)
        second = RewardEnv(World("pendulum", "weak"), scorer)
        for env in [first, second]:
            self.addCleanup(env.close)
            env.reset(seed=123)
        a = np.ones(1, dtype=np.float32)
        y1, r1, *_ = first.step(a)
        y2, r2, *_ = second.step(a)
        self.assertGreater(abs(y1[-1] - y2[-1]), 0.01)
        self.assertAlmostEqual(r1, r2)
        self.assertAlmostEqual(r1, y1[-1], delta=1e-6)

    def test_potential_telescopes(self):
        import torch

        from suite.learners import shaping
        from suite.worlds import GAMMA

        states = torch.linspace(0.2, 0.9, 11).reshape(-1, 1)
        end = torch.zeros_like(states[:-1])
        end[-1] = 1.0
        term = shaping(torch.square, states[:-1], states[1:], end)
        total = (term.ravel() * GAMMA ** torch.arange(10)).sum()
        self.assertAlmostEqual(float(total), 0.2**2, places=6)
