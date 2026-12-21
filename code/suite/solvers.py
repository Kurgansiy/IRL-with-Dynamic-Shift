"""Stress the local two-atom solution against a global solver at rank two."""

from time import perf_counter

import numpy as np

from shift.minimax import minimax_reward
from shift.newton import newton_reward

from .common import COLORS, pyplot, save_arrays, save_csv, save_fig, seed_for
from .shaping import occupancy, plan


def compare(P, D, expert, h, gamma, temp, budget, steps, angles):
    states, actions = expert.shape
    nu = np.full(states, 1 / states)
    T = (P * expert[:, :, None]).sum(1)
    mu = np.linalg.solve(np.eye(states) - T.T + np.ones_like(T), np.ones(states))
    rho = mu[:, None] * expert
    Q = P + h * D
    # Independent coordinates from a Cholesky factor. The nonconstant effects
    # lie in a 2D plane, so an equally spaced circle covers the entire boundary.
    B = (np.eye(states)[:, None, :] - gamma * P).reshape(-1, states)
    G = B.T @ (rho.ravel()[:, None] * B)
    r0 = temp * np.log(expert.ravel())
    center = r0 - B @ np.linalg.solve(G, B.T @ (rho.ravel() * r0))
    slack = budget**2 - rho.ravel() @ center**2
    root = np.sqrt(slack) * np.linalg.inv(np.linalg.cholesky(G).T)
    Y = gamma * h * D.reshape(-1, states) @ root
    _, singular, v = np.linalg.svd(Y, full_matrices=False)
    if singular[1] < 1.0e-10 or singular[2] > 1.0e-10:
        raise ValueError("Expected a rank-two perturbation")
    t = np.arange(angles) * 2 * np.pi / angles
    grid = np.stack((np.cos(t), np.sin(t)), axis=1) @ v[:2]
    alternatives = center + grid @ (B @ root).T
    optima = plan(Q, alternatives, gamma, temp)
    # For any fixed candidate the gradient is Y.T @ (d_opt - d_candidate).
    # Its norm is at most 2s. At the sphere maximum it is radial. By convexity,
    # the loss to the nearest point is at most s times squared chord length.
    mesh = np.linalg.norm(Y, axis=1).max() * (np.pi / angles) ** 2

    def worst(pi):
        d = occupancy(Q, pi[None], gamma)
        risks = temp * (d * (np.log(pi) - np.log(optima))).sum((1, 2))
        return risks.max()

    common = dict(temp=temp, gamma=gamma, budget=budget)
    start = perf_counter()
    fw = minimax_reward(P, Q, expert, rho, nu, steps=steps, **common)
    duration = perf_counter() - start
    if fw.rank != 2:
        raise ValueError("Unexpected effective rank")
    row = dict(
        h=h,
        angles=angles,
        mesh=mesh,
        fw_steps=steps,
        fw_seconds=duration,
        fw_rank=fw.rank,
        fw_directions=fw.directions,
        fw_certificate=fw.certificate,
        fw_lower=fw.lower.max(),
        bc=worst(expert),
        ls=worst(plan(Q, center, gamma, temp)[0]),
        fw=worst(plan(Q, fw.reward, gamma, temp)[0]),
    )
    lower = row["fw_lower"]
    candidates = ["bc", "ls", "fw"]
    for k in [1, 2, 5]:
        prefix = "newton" + str(k)
        row[prefix] = row[prefix + "_dual"] = row[prefix + "_residual"] = float("nan")
        row[prefix + "_failure"] = ""
        start = perf_counter()
        try:
            solution = newton_reward(P, D, h, expert, rho, nu, steps=k, **common)
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
            row[prefix + "_seconds"] = perf_counter() - start
            row[prefix + "_failure"] = str(exc)
        else:
            row[prefix + "_seconds"] = perf_counter() - start
            row[prefix] = worst(solution.policy)
            row[prefix + "_dual"] = solution.dual
            row[prefix + "_residual"] = solution.residuals[-1]
            candidates.append(prefix)
            lower = max(lower, solution.dual)
    row["lower"] = lower
    row["upper"] = min(row[c] for c in candidates) + mesh
    if row["upper"] + 1e-9 < lower or row["fw"] - row["upper"] > fw.certificate + 1e-9:
        raise ArithmeticError("Inconsistent primal and dual evaluations")
    return row, fw


def run(folder, seed, models, steps, angles):
    import pandas as pd

    rows, histories = [], []
    levels = [0.01, 0.3, 0.9] if models == 1 else [0.003, 0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
    for i in range(models):
        rng = np.random.default_rng(seed_for(seed, "dense", i))
        P, Q = rng.dirichlet(np.full(3, 0.8), size=(2, 3, 4))
        expert = rng.dirichlet(np.full(4, 2.0), size=3)
        gamma, temp, budget = 0.9, 0.8, 1.6
        save_arrays(
            folder / f"source_{i:03d}.npz",
            P=P,
            D=Q - P,
            pi=expert,
            gamma=gamma,
            temp=temp,
            budget=budget,
        )
        for h in levels:
            stats, fw = compare(P, Q - P, expert, h, gamma, temp, budget, steps, angles)
            rows.append(dict(model=i, **stats))
            histories.extend(
                dict(model=i, h=h, iteration=j, lower=b, certificate=c)
                for j, (b, c) in enumerate(zip(fw.lower, fw.certificates))
            )
    save_csv(folder / "solvers.csv", rows)
    save_csv(folder / "iterations.csv", histories)
    data = pd.DataFrame(rows)
    plt = pyplot()
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.4), layout="constrained")
    for j, name in enumerate(["ls", "fw", "newton1", "newton5"]):
        y = (data[name] + data.mesh - data.lower) / data.upper
        val = y.groupby(data.h).median()
        ax[0].plot(val.index, val.values, ".-", color=COLORS[j], label=name)
    ax[0].set(
        xscale="log",
        yscale="log",
        title="A  Relative gap on successful runs",
        xlabel="Shift",
        ylabel="Median gap / upper bound",
    )
    ax[0].legend(fontsize=8)
    rate = data.newton5.isna().groupby(data.h).mean()
    ax[1].plot(rate.index, rate.values, ".-", color=COLORS[1])
    ax[1].set(
        xscale="log",
        ylim=(-0.035, 1.035),
        title="B  Newton rejected the local fit",
        xlabel="Shift",
        ylabel="Fraction of models",
    )
    save_fig(fig, folder / "solvers")
