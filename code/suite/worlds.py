"""Deterministic Gymnasium shifts and a frozen source dynamics oracle."""

import gymnasium as gym
import numpy as np

from suite.protocol import SHIFTS

IDS = dict(
    pointmaze="PointMaze_UMaze-v3",
    halfcheetah="HalfCheetah-v5",
    ant="Ant-v5",
    reacher="Reacher-v5",
    pendulum="Pendulum-v1",
    cartpole="CartPole-v1",
)
GAMMA = 0.99


class World(gym.Env):
    """Normalized actions and Markov observations, with reproducible one-step replay."""

    def __init__(self, name, shift="source", render=False):
        if shift not in SHIFTS[name]:
            raise ValueError((name, shift))
        self.name, self.shift = name, shift
        self.mujoco = name not in ("pendulum", "cartpole")
        kwargs = dict(render_mode="rgb_array" if render else None)
        if name == "pointmaze":
            import gymnasium_robotics

            gym.register_envs(gymnasium_robotics)
            gate = dict(source=3, mirror=1, middle=2)[shift]
            maze = [[1] * 5, [1, 0, 0, 0, 1], [1] * 5, [1, 0, 0, 0, 1], [1] * 5]
            maze[2][gate] = 0
            kwargs.update(maze_map=maze, reward_type="dense", continuing_task=True, reset_target=False)
        elif name == "ant":
            kwargs.update(include_cfrc_ext_in_observation=False, terminate_when_unhealthy=False)
        self.env = gym.make(IDS[name], **kwargs)
        u = self.env.unwrapped
        if self.mujoco:
            import mujoco

            sim = u.point_env if name == "pointmaze" else u
            self.sim = sim
            model = sim.model
            # The next state must not depend on unobserved solver history.
            model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_WARMSTART)
            if shift == "gravity":
                model.opt.gravity[2] = -3.71
            if shift == "wind":
                model.opt.wind[0] = -4.0
                model.opt.density = 1.2
            if shift == "weak":
                model.actuator_gear *= 0.6
            if shift == "disabled":
                model.actuator_gear[:2] = 0.0
            if shift == "slip":
                model.geom_friction[:, 0] *= 0.35
            if shift == "viscous":
                model.dof_damping *= 3.0
        elif name == "pendulum":
            if shift == "mass":
                u.m *= 1.5
            if shift == "gravity":
                u.g *= 0.5
        else:
            if shift == "length":
                u.length *= 1.6
            if shift == "mass":
                u.masspole *= 2.0
            u.total_mass, u.polemass_length = u.masspole + u.masscart, u.masspole * u.length
            self.force = u.force_mag
        self.power = 0.55 if not self.mujoco and shift == "weak" else 1.0
        native = self.env.action_space
        self.scale = np.ones(1) if name == "cartpole" else native.high
        self.action_space = gym.spaces.Box(-1.0, 1.0, self.scale.shape, dtype=np.float32)
        size = 6 if name == "pointmaze" else self.env.observation_space.shape[0]
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (size,), dtype=np.float32)

    def _obs(self, x):
        if self.name == "pointmaze":
            x = np.r_[x["observation"], x["desired_goal"]]
        return np.asarray(x, dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.name == "pointmaze":
            options = {"reset_cell": np.array([1, 1]), "goal_cell": np.array([3, 1])}
        x, info = self.env.reset(seed=seed, options=options)
        return self._obs(x), info

    def step(self, action):
        act = self.scale * action * self.power
        if self.name == "cartpole":
            # Use CartPole's equations with a continuously controllable force.
            self.env.unwrapped.force_mag = abs(float(act[0])) * self.force
            act = int(act[0] > 0)
        if self.name == "ant":
            # Synchronize derived body positions before the velocity reward.
            import mujoco

            mujoco.mj_forward(self.sim.model, self.sim.data)
        x, reward, done, truncated, info = self.env.step(act)
        return self._obs(x), float(reward), done, truncated, info

    def at(self, x, action):
        """Query the same source kernel at arbitrary state-action pairs, even on target.

        Terminations are absorbing for shaping. Time-limit truncation bootstraps.
        """
        u = self.env.unwrapped
        if self.name == "pendulum":
            u.state = np.array([np.arctan2(x[1], x[0]), x[2]], dtype=float)
        elif self.name == "cartpole":
            u.state = np.array(x, dtype=float)
            u.steps_beyond_terminated = None
        else:
            import mujoco

            sim = self.sim
            mujoco.mj_resetData(sim.model, sim.data)
            if self.name == "pointmaze":
                pos, vel = x[:2], x[2:4]
                u.goal = np.asarray(x[4:], dtype=float)
            elif self.name == "reacher":
                pos, vel = np.r_[np.arctan2(x[2:4], x[:2]), x[4:6]], np.r_[x[6:8], 0.0, 0.0]
            else:
                skip = 2 if self.name == "ant" else 1
                k = sim.model.nq - skip
                pos, vel = np.r_[np.zeros(skip), x[:k]], x[k:]
            sim.set_state(np.asarray(pos, dtype=float), np.asarray(vel, dtype=float))
        y, reward, done, _, _ = self.step(action)
        return y, reward, done

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()


class RewardEnv(gym.Wrapper):
    """Train with only the learned reward. Never shape with a target successor."""

    def __init__(self, env, scorer):
        super().__init__(env)
        self.source = World(env.name)
        self.source.reset(seed=0)
        self.scorer = scorer

    def reset(self, **kwargs):
        self.last, info = self.env.reset(**kwargs)
        return self.last, info

    def step(self, a):
        y, _, term, trunc, _ = self.env.step(a)
        source_y, _, source_term = self.source.at(self.last, a)
        r = self.scorer(self.last, a, source_y, float(source_term))
        self.last = y
        return y, r, term, trunc, {}

    def close(self):
        self.source.close()
        self.env.close()
