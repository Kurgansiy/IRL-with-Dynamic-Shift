"""Local neural baseline variants with a shared squashed Gaussian SAC backend.

Not upstream implementations. Protocol, differences and citations are in BENCHMARKS.md.
All fitting except expert simulation receives only states, normalized actions,
successors and terminal flags. Canonicalization fits a source potential once.
"""

from copy import deepcopy

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from torch import nn
from torch.nn import functional as F

from .worlds import GAMMA, World

TEMP = 0.1


def net(d, width):
    return nn.Sequential(
        nn.Linear(d, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1)
    )


def logp(actor, s, a):
    mean, std, _ = actor.get_action_dist_params(s)
    value = actor.action_dist.proba_distribution(mean, std).log_prob(a.clamp(-0.999999, 0.999999))
    return value[:, None]


def field(model, s, a):
    return model(torch.cat([s, a], 1))


def shaping(f, s, y, terminal):
    return f(s) - GAMMA * (1 - terminal) * f(y)


class Reward(nn.Module):
    def __init__(self, method, state, action, width):
        super().__init__()
        self.method = method
        self.r = net(state + action, width)
        self.v = net(state, width)
        self.f = net(state, width)
        self.register_buffer("scale", torch.ones(()))
        self.actor = None

    def base(self, s, a, y, done):
        if self.method in ("log", "anchor"):
            result = TEMP * logp(self.actor, s, a)
            if self.method == "anchor":
                result = result - shaping(self.v, s, y, done)
            return result
        if self.method == "iq":
            return field(self.r, s, a) - GAMMA * (1 - done) * self.v(y)
        return field(self.r, s, a)

    def forward(self, s, a, y, done, mode):
        r = self.base(s, a, y, done)
        if mode == "ls":
            return r + shaping(self.f, s, y, done)
        if mode == "scale":
            return r * self.scale
        if mode != "raw":
            raise ValueError(mode)
        return r

    def scorer(self, mode):
        self.cpu().eval()

        @torch.inference_mode()
        def score(s, a, y, done):
            r = self(
                *(torch.as_tensor(z, dtype=torch.float32).reshape(1, -1) for z in [s, a, y, done]), mode
            ).item()
            if not np.isfinite(r):
                raise ArithmeticError("Nonfinite learned reward")
            return r

        return score


class Relabel(ReplayBuffer):
    """Recompute imitation rewards on every SAC replay sample."""

    fn = None

    @torch.no_grad()
    def sample(self, batch_size, env=None):
        x = super().sample(batch_size, env)
        if self.fn is None:
            raise RuntimeError("Missing reward")
        r = self.fn(x.observations, x.actions, x.next_observations, x.dones)
        return x._replace(rewards=r)


def agent(env, seed, cfg, device, replay=False):
    return SAC(
        "MlpPolicy",
        env,
        seed=seed,
        device=device,
        gamma=GAMMA,
        learning_rate=3.0e-4,
        ent_coef=TEMP,
        batch_size=cfg["batch"],
        policy_kwargs=dict(net_arch=[cfg["width"]] * 2),
        learning_starts=cfg["warmup"],
        train_freq=1,
        gradient_steps=1,
        buffer_size=cfg["buffer"],
        replay_buffer_class=Relabel if replay else ReplayBuffer,
        verbose=0,
    )


def tensor_data(demo, device):
    return tuple(
        torch.as_tensor(demo[k], device=device, dtype=torch.float32) for k in ("s", "a", "y", "done")
    )


def draw(data, batch):
    idx = torch.randint(len(data[0]), (batch,), device=data[0].device)
    return tuple(x[idx] for x in data)


def optimize(opt, loss):
    if not torch.isfinite(loss):
        raise ArithmeticError("Nonfinite training loss")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], 10.0, error_if_nonfinite=True)
    opt.step()


def optimizer(module):
    return torch.optim.Adam(module.parameters(), lr=3.0e-4)


def offline(name, model, data, cfg, device, seed):
    """Behavior cloning, a zero-action anchor and offline chi-square IQ."""
    env = World(name)
    actor = agent(env, seed, cfg, device).actor
    env.close()
    opt = optimizer(actor)
    batch = cfg["batch"]
    for _ in range(cfg["fit"]):
        s, a, _, _ = draw(data, batch)
        optimize(opt, -logp(actor, s, a).mean())
    if model.method == "iq":
        qopt, vopt = optimizer(model.r), optimizer(model.v)
        # Expert-only IQ loss with chi-square regularization on the implicit
        # reward. Reparameterized actor estimates V and follows soft Q.
        for _ in range(cfg["fit"]):
            s, a, y, done = draw(data, batch)
            both = torch.cat([s, y])
            act, log = actor.action_log_prob(both)
            new = field(model.r, both, act) - TEMP * log[:, None]
            optimize(vopt, F.mse_loss(model.v(both), new.detach()))
            q = field(model.r, s, a)
            implicit = q - GAMMA * (1 - done) * model.v(y).detach()
            # Keep the derivative of V(s) with respect to Q, holding actor fixed.
            value = field(model.r, s, act[: len(s)].detach()) - TEMP * log[: len(s), None].detach()
            optimize(qopt, (value - q + 0.25 * implicit.square()).mean())
            sampled, lp = actor.action_log_prob(s)
            optimize(opt, (TEMP * lp[:, None] - field(model.r, s, sampled)).mean())
        return
    model.actor = actor.requires_grad_(False)
    if model.method == "anchor":
        src = World(name)
        src.reset(seed=seed)
        x = data[0].cpu().numpy()
        actions = np.zeros_like(data[1].cpu().numpy())
        nxt, _, terminal = zip(*(src.at(s, a) for s, a in zip(x, actions)))
        src.close()
        anchor_data = tensor_data(
            dict(s=x, a=actions, y=np.array(nxt), done=np.array(terminal)[:, None]), device
        )
        opt = optimizer(model.v)
        for _ in range(cfg["fit"]):
            z = draw(anchor_data, batch)
            optimize(opt, model.base(*z).square().mean())


def online(name, model, data, cfg, device, seed):
    """MaxEnt occupancy ascent, AIRL and a one-history TRIRL variant."""
    env = World(name)
    gen = agent(gym.wrappers.TransformReward(env, lambda _: 0.0), seed, cfg, device, replay=True)
    memory = gen.replay_buffer

    # Source simulator rewards are never used by the learner.
    def zero(s, a, y, done):
        return torch.zeros_like(done)

    memory.fn = zero
    gen.learn(cfg["warmup"], reset_num_timesteps=True)
    r_opt = optimizer(model.r)
    airl_opt = torch.optim.Adam([*model.v.parameters(), *model.r.parameters()], lr=3.0e-4)
    for epoch in range(cfg["rounds"]):
        if epoch % 10 == 0 and cfg["rounds"] >= 10:
            print(f"{model.method}   round {epoch + 1}/{cfg['rounds']}", flush=True)
        prev_pi = gen.policy.make_actor().to(device)
        prev_pi.load_state_dict(gen.actor.state_dict())
        prev_pi.requires_grad_(False)
        recent = min(memory.size(), cfg["block"])
        at = (memory.pos - recent + np.arange(recent)) % memory.buffer_size
        rollout = tuple(
            torch.as_tensor(x[at, 0], device=device)
            for x in (
                memory.observations,
                memory.actions,
                memory.next_observations,
                memory.dones[:, :, None] * (1 - memory.timeouts[:, :, None]),
            )
        )
        if model.method == "trirl":
            # One-step history. Log density ratio via BCE on current occupancies.
            disc = net(data[0].shape[1] + data[1].shape[1], cfg["width"]).to(device)
            dopt = optimizer(disc)
            prev = deepcopy(model.r).requires_grad_(False)
            if epoch == 0:
                for p in prev.parameters():
                    p.zero_()
            eta, eps = 2.0 / (1 + 0.1 * epoch), 0.25
        for _ in range(cfg["disc"]):
            expert, policy = draw(data, cfg["batch"]), draw(rollout, cfg["batch"])
            if model.method == "airl":

                def logits(s, a, y, done):
                    # f = g + gamma h(s') - h(s), discriminator logit f/T - log pi.
                    return (field(model.r, s, a) - shaping(model.v, s, y, done)) / TEMP - logp(
                        prev_pi, s, a
                    )

                loss = F.softplus(-logits(*expert)) + F.softplus(logits(*policy))
                optimize(airl_opt, loss.mean())
            elif model.method == "trirl":
                loss = F.softplus(-field(disc, *expert[:2])) + F.softplus(field(disc, *policy[:2]))
                optimize(dopt, loss.mean())
            else:
                # Regularized stochastic ascent on expert-minus-agent reward.
                re = field(model.r, *expert[:2])
                rp = field(model.r, *policy[:2])
                optimize(r_opt, (rp - re + 0.5 * (re.square() + rp.square())).mean())
        if model.method == "trirl":
            disc.requires_grad_(False)
            for _ in range(cfg["disc"]):
                expert, policy = draw(data, cfg["batch"]), draw(rollout, cfg["batch"])
                s, a = [torch.cat(pair) for pair in zip(expert[:2], policy[:2])]
                lr = eps / (1 + eta)
                corrected = (1 - lr) * field(prev, s, a) + lr * TEMP * field(disc, s, a)
                optimize(r_opt, F.mse_loss(field(model.r, s, a), corrected))

            def transfer(s, a, y, done):
                intermediate = (1 - eps) * field(prev, s, a) + eps * TEMP * field(disc, s, a)
                return (intermediate + eta * TEMP * logp(prev_pi, s, a)) / (1 + eta)

            memory.fn = transfer
        elif model.method == "airl":

            def airl_reward(s, a, y, done):
                # SAC supplies its own -T log pi term.
                return field(model.r, s, a) - shaping(model.v, s, y, done)

            memory.fn = airl_reward
        else:
            memory.fn = model.base
        gen.learn(cfg["block"], reset_num_timesteps=False)
    env.close()


def train(method, name, demo, seed, cfg, device):
    data = tensor_data(demo, device)
    model = Reward(method, data[0].shape[1], data[1].shape[1], cfg["width"]).to(device)
    fn = offline if method in ("log", "anchor", "iq") else online
    fn(name, model, data, cfg, device, seed)
    model.requires_grad_(False)
    model.f.requires_grad_(True)
    with torch.no_grad():
        original = torch.cat(
            [model.base(*[z[i : i + 2048] for z in data]) for i in range(0, len(data[0]), 2048)]
        )
    opt = optimizer(model.f)
    for _ in range(cfg["fit"]):
        s, y, done, r = draw((data[0], data[2], data[3], original), cfg["batch"])
        optimize(opt, (r + shaping(model.f, s, y, done)).square().mean())
    with torch.no_grad():
        fit = original + shaping(model.f, data[0], data[2], data[3])
        raw_rms, ls_rms = original.square().mean().sqrt(), fit.square().mean().sqrt()
        model.scale.copy_(ls_rms / raw_rms.clamp_min(1.0e-8))
    return model.cpu().eval(), dict(
        raw_rms=raw_rms.item(), ls_rms=ls_rms.item(), ratio=model.scale.item()
    )


def restore(method, name, cfg, path):
    env = World(name)
    model = Reward(method, env.observation_space.shape[0], env.action_space.shape[0], cfg["width"])
    if method in ("log", "anchor"):
        model.actor = agent(env, 0, cfg, "cpu").actor
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    env.close()
    return model.cpu().eval()
