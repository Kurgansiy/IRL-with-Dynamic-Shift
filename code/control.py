"""Optional continuous-control suite. Each (world, seed) is independently runnable."""

import os

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.utils import set_random_seed

from suite.common import (
    COLORS,
    checkpoint,
    metadata,
    pyplot,
    save_arrays,
    save_csv,
    save_fig,
    save_json,
    seed_for,
    writing,
)
from suite.learners import TEMP, agent, restore, train
from suite.protocol import METHODS, SETTINGS
from suite.worlds import GAMMA, SHIFTS, RewardEnv, World


def learn(model, steps):
    def progress(context, _):
        t = context["self"].num_timesteps
        if t % 25000 == 0:
            print(f"SAC   {t:,}/{steps:,} steps", flush=True)
        return True

    model.learn(steps, callback=progress)


def demonstrate(folder, name, seed, cfg, device):
    env = World(name)
    expert = agent(env, seed, cfg, device)
    learn(expert, cfg["expert"])
    expert.save(folder / "expert.zip")
    obs, _ = env.reset(seed=seed_for(seed, "demo"))
    path = []
    for _ in range(cfg["demos"]):
        # Sample the temperature-regularized policy, including exploration variance.
        a = expert.predict(obs, deterministic=False)[0]
        y, _, done, trunc, _ = env.step(a)
        path.append((obs, a, y, [float(done)]))
        obs = env.reset()[0] if done or trunc else y
    save_arrays(folder / "demo.npz", **dict(zip(("s", "a", "y", "done"), map(np.stack, zip(*path)))))
    env.close()


def fit_reward(path, demo_path, method, name, seed, cfg, device):
    set_random_seed(seed, using_cuda=device.startswith("cuda"))
    with np.load(demo_path) as demo:
        model, numbers = train(method, name, demo, seed, cfg, device)
    with writing(path / "reward.pt", True) as f:
        torch.save(model.state_dict(), f)
    save_json(path / "norm.json", numbers)


def evaluate(path, policy, name, shift, method, mode, seed, cfg, frames):
    env = World(name, shift, render=frames)
    src = World(name)
    src.reset(seed=seed)
    rows, pictures, trace = [], [], []
    for episode in range(cfg["episodes"]):
        obs, _ = env.reset(seed=seed_for(seed, "eval", episode))
        native, frozen, disc, success = 0.0, 0.0, 0.0, False
        for k in range(env.env.spec.max_episode_steps):
            if isinstance(policy, SAC):
                a = policy.predict(obs, deterministic=True)[0]
            else:
                with torch.no_grad():
                    a = policy(torch.as_tensor(obs)[None], deterministic=True).numpy()[0]
            y, r, done, trunc, info = env.step(a)
            # Track both the native benchmark score and a reward fixed across shifts.
            _, orig, _ = src.at(obs, a)
            frozen += orig
            native += r
            disc += (1 - GAMMA) * GAMMA**k * orig
            success |= bool(info.get("success", False))
            if episode == 0:
                trace.append(np.r_[obs, a, orig, r])
                if frames and k % 4 == 0:
                    pictures.append(env.render())
            obs = y
            if done or trunc:
                break
        rows.append(
            dict(
                world=name,
                seed=seed,
                shift=shift,
                method=method,
                mode=mode,
                episode=episode,
                native=native,
                frozen=frozen,
                discounted=disc,
                success=int(success) if name == "pointmaze" else "",
                length=k + 1,
            )
        )
    save_csv(path / "episodes.csv", rows)
    save_arrays(path / "rollout.npz", observations_actions_scores=np.array(trace))
    if pictures:
        import imageio.v3 as iio

        iio.imwrite(path / "rollout.gif", np.stack(pictures), duration=90, loop=0)
    env.close()
    src.close()


def deploy(path, source, fit, name, shift, method, mode, seed, cfg, device, frames):
    world = World(name, shift)
    if method == "expert":
        policy = SAC.load(source / "expert.zip", device="cpu")
    elif method == "bc":
        policy = restore("log", name, cfg, fit / "reward.pt").actor
    else:
        if method != "native":
            reward = restore(method, name, cfg, fit / "reward.pt")
            world = RewardEnv(world, reward.scorer(mode))
        # Same initial policy, interaction budget and training seed in each pair.
        policy = agent(world, seed_for(seed, "replan", shift), cfg, device)
        learn(policy, cfg["replan"])
        with writing(path / "actor.pt", True) as f:
            torch.save(policy.actor.cpu().state_dict(), f)
        policy.policy.to("cpu")
    world.close()
    evaluate(path, policy, name, shift, method, mode, seed, cfg, frames)


def report(out):
    parts = [
        p for p in out.glob("*/*/targets/*/*/*/episodes.csv") if (p.parent / "complete.json").is_file()
    ]
    if not parts:
        raise ValueError("No completed evaluations found")
    data = pd.concat([pd.read_csv(p) for p in sorted(parts)], ignore_index=True)
    with writing(out / "episodes.csv") as f:
        data.to_csv(f, index=False)
    # Each seed is a statistical unit. The tails below are over shifted worlds,
    # not over episodes, and the low 10% is one shift for small test suites.
    by = ["world", "seed", "shift", "method", "mode"]
    av = data.groupby(by, as_index=False)[["native", "frozen", "discounted", "success"]].mean()
    with writing(out / "by_seed.csv") as f:
        av.to_csv(f, index=False)
    comparisons, aggregate, scale_tests = [], [], []
    for (name, method, seed), frame in av.groupby(["world", "method", "seed"]):
        for score in ("native", "frozen", "discounted"):
            table = frame.pivot(index="shift", columns="mode", values=score)
            if not {"raw", "ls"}.issubset(table.columns):
                continue
            table = table.dropna(subset=["raw", "ls"])
            for shift, row in table.iterrows():
                comparisons.append(
                    dict(
                        world=name,
                        method=method,
                        seed=seed,
                        score=score,
                        shift=shift,
                        raw=row.raw,
                        ls=row.ls,
                        gain=row.ls - row.raw,
                    )
                )
            src = table.loc["source"] if "source" in table.index else None
            target = table.drop("source", errors="ignore")
            if len(target) == len(SHIFTS[name]) - 1 and src is not None:
                if "scale" in target and target.scale.notna().all():
                    scale_tests.append(
                        dict(
                            world=name,
                            method=method,
                            seed=seed,
                            score=score,
                            scaled=target.scale.mean(),
                            ls=target.ls.mean(),
                            gain=(target.ls - target.scale).mean(),
                        )
                    )
                count = int(np.ceil(0.1 * len(target)))
                aggregate.append(
                    dict(
                        world=name,
                        method=method,
                        seed=seed,
                        score=score,
                        source_gain=src.ls - src.raw if src is not None else np.nan,
                        shifts=len(target),
                        raw=target.raw.mean(),
                        ls=target.ls.mean(),
                        gain=(target.ls - target.raw).mean(),
                        low10_gain=target.ls.nsmallest(count).mean()
                        - target.raw.nsmallest(count).mean(),
                    )
                )
    if not aggregate:
        return
    if scale_tests:
        save_csv(out / "scale_pairs.csv", scale_tests)
        scaled = pd.DataFrame(scale_tests).groupby(["world", "score", "method"])
        with writing(out / "scale_summary.csv") as f:
            scaled.agg(
                seeds=("gain", "size"),
                mean_gain=("gain", "mean"),
                se=("gain", "sem"),
                scaled=("scaled", "mean"),
                ls=("ls", "mean"),
            ).reset_index().to_csv(f, index=False)
    save_csv(out / "pairs.csv", comparisons)
    save_csv(out / "target_pairs.csv", aggregate)
    g = pd.DataFrame(aggregate).groupby(["world", "score", "method"])
    summary = g.agg(
        seeds=("gain", "size"),
        mean_gain=("gain", "mean"),
        se=("gain", "sem"),
        raw=("raw", "mean"),
        ls=("ls", "mean"),
        low10_gain=("low10_gain", "mean"),
        source_gain=("source_gain", "mean"),
    ).reset_index()
    with writing(out / "summary.csv") as f:
        summary.to_csv(f, index=False)
    plt = pyplot()
    names = sorted(summary.world.unique())
    fig, axes = plt.subplots(
        len(names), 1, figsize=(7, 2.4 * len(names)), layout="constrained", squeeze=False
    )
    for name, ax in zip(names, axes.ravel()):
        subset = summary[(summary.world == name) & (summary.score == "discounted")]
        x = np.arange(len(subset))
        ax.axhline(0.0, color=".6", lw=0.7)
        ax.bar(x, subset.mean_gain, color=COLORS[0])
        keep = subset.se.notna().values
        if keep.any():
            ax.errorbar(
                x[keep], subset.mean_gain[keep], yerr=subset.se[keep], color=".2", fmt="none", capsize=3
            )
        ax.set(title=name, xticks=x, xticklabels=subset.method, ylabel="LS − raw (fixed return)")
    save_fig(fig, out / "control")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=SETTINGS, default="smoke")
    p.add_argument("--worlds", nargs="+", choices=SHIFTS, default=["pendulum"])
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--seeds", nargs="+", type=int, default=[2027])
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path)
    p.add_argument("--frames", action="store_true")
    p.add_argument("--scale-control", action="store_true")
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--fit-only", action="store_true")
    p.add_argument("--no-report", action="store_true")
    for k in ["expert", "demos", "replan", "episodes", "fit", "rounds"]:
        p.add_argument("--" + k, type=int)
    args = p.parse_args()
    out = args.out or Path("runs/control") / args.profile
    if args.report_only:
        report(out)
        return
    torch.set_num_threads(1)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("Requested CUDA device is unavailable")
    cfg = SETTINGS[args.profile].copy()
    for k in cfg:
        if getattr(args, k, None) is not None:
            cfg[k] = getattr(args, k)
    if min(cfg.values()) < 1 or min(cfg["expert"], cfg["replan"]) <= cfg["warmup"]:
        p.error("Use positive sizes, with expert and replan steps above the warm-up")
    if min(args.seeds) < 0 or max(args.seeds) >= 2**32:
        p.error("Seeds must lie in [0, 2**32)")
    meta = metadata()
    settings = dict(
        config=cfg, code=meta["code_sha256"], temperature=TEMP, gamma=GAMMA, frames=args.frames
    )
    manifest = out / "run.json"
    if manifest.exists() and json.loads(manifest.read_text())["settings"] != settings:
        p.error("Code or config changed. Choose a new output folder with --out.")
    if not manifest.exists():
        save_json(manifest, dict(settings=settings, environment=meta, command=sys.argv))
    print(
        "Units per seed",
        {w: len(SHIFTS[w]) * (3 + len(args.methods) * (2 + args.scale_control)) for w in args.worlds},
        flush=True,
    )

    def run(folder, func):
        if not (folder / "complete.json").is_file():
            print("Starting", folder, flush=True)
        print(folder, checkpoint(folder, settings, func), flush=True)

    for name in args.worlds:
        for seed in args.seeds:
            root = out / name / str(seed)
            source = root / "source"
            run(source, lambda f: demonstrate(f, name, seed, cfg, args.device))
            methods = list(dict.fromkeys(["log"] + args.methods))
            for method in methods:
                fit = root / "rewards" / method
                run(
                    fit,
                    lambda f: fit_reward(
                        f, source / "demo.npz", method, name, seed_for(seed, method), cfg, args.device
                    ),
                )
            if args.fit_only:
                continue
            modes = ["raw", "ls"] + (["scale"] if args.scale_control else [])
            for shift in SHIFTS[name]:
                for method in ["bc", "expert", "native"] + args.methods:
                    fit = root / "rewards" / ("log" if method == "bc" else method)
                    for mode in ["reference"] if method in ["bc", "expert", "native"] else modes:
                        target = root / "targets" / shift / method / mode
                        run(
                            target,
                            lambda f: deploy(
                                f,
                                source,
                                fit,
                                name,
                                shift,
                                method,
                                mode,
                                seed,
                                cfg,
                                args.device,
                                args.frames,
                            ),
                        )
    if not args.fit_only and not args.no_report:
        report(out)


if __name__ == "__main__":
    main()
