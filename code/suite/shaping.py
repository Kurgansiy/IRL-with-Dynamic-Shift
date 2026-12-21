"""Controlled attack on invariance with an exact rank-one adversary."""

import numpy as np
from scipy.special import logsumexp

from .common import COLORS, pyplot, save_arrays, save_csv, save_fig


def plan(P, rewards, gamma, temp):
    """Batch soft value iteration, stopping on a policy-invariant span residual."""
    n, m = P.shape[:2]
    reward = np.asarray(rewards).reshape(-1, n, m)
    v = np.zeros((len(reward), n))
    for _ in range(1500):
        q = (reward + gamma * (v @ P.reshape(-1, n).T).reshape(reward.shape)) / temp
        z = logsumexp(q, axis=-1)
        w = temp * z
        if np.max(np.ptp(w - v, axis=1)) < 2e-12:
            return np.exp(q - z[:, :, None])
        v = w - w[:, :1]
    raise ArithmeticError("Bellman iteration did not converge")


def occupancy(P, pi, gamma):
    n = len(P)
    T = np.einsum("bsa,sat->bst", pi, P)
    nu = np.full((len(pi), n, 1), (1 - gamma) / n)
    state = np.linalg.solve(np.eye(n) - gamma * T.transpose(0, 2, 1), nu)
    return state * pi


def canonical(rewards, B, rho):
    """Weighted orthogonal projection onto the complement of source shaping."""
    G = B.T @ (rho[:, None] * B)
    f = np.linalg.solve(G, B.T @ (rewards * rho).T).T
    return rewards - f @ B.T


def run(folder, seed, count):
    rng = np.random.default_rng(seed)
    n, m, gamma, temp = 12, 4, 0.91, 0.7
    P = rng.dirichlet(np.full(n, 0.55), size=(n, m))
    R = rng.normal(0.0, 0.6, size=(1, n * m))
    pi = plan(P, R, gamma, temp)
    T = (pi[0, :, :, None] * P).sum(1)
    mu = np.linalg.solve(np.eye(n) - T.T + np.ones((n, n)), np.ones(n))
    rho = (mu[:, None] * pi[0]).ravel()
    B = (np.eye(n)[:, None] - gamma * P).reshape(-1, n)
    G = B.T @ (rho[:, None] * B)
    L = np.linalg.cholesky(G)
    radius = 1.0
    u = rng.normal(size=(count, n))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    random_f = radius * np.linalg.solve(L.T, u.T).T
    # One edge change makes the target displacement a scalar times e_x.
    # Along that line the true regret is monotone outwards on both sides.
    v = np.eye(n)[1] - P[0, 0]
    g = np.linalg.solve(G, v)
    g *= radius / np.sqrt(v @ g)
    f = np.vstack([np.zeros(n), random_f, g, -g])
    raw = R + f @ B.T
    projected = canonical(raw, B, rho)
    error = np.max(np.abs(projected - projected[0]))
    if error > 1e-9:
        raise ArithmeticError("Projection did not remove shaping")
    source_gap = np.max(np.abs(plan(P, raw, gamma, temp) - pi))
    np.testing.assert_allclose(source_gap, 0, atol=1.0e-9)
    rows, summary = [], []
    for h in (0.0, 0.05, 0.2, 0.5, 0.9):
        Q = P.copy()
        Q[0, 0] += h * v
        optimal = plan(Q, R, gamma, temp)
        for method, rewards in [("raw", raw), ("canonical", projected)]:
            policy = plan(Q, rewards, gamma, temp)
            d = occupancy(Q, policy, gamma)
            loss = temp * np.sum(d * np.log(policy / optimal), axis=(1, 2))
            distance = np.max(np.abs(policy - policy[0]), axis=(1, 2))
            if loss[1:-2].max() > max(loss[-2:]) + 1e-9:
                raise ArithmeticError("Violation of the rank-one attack bound")
            for i in range(len(policy)):
                kind = "truth" if i == 0 else ("sphere" if i <= count else "endpoint")
                rows.append(
                    dict(
                        h=h, method=method, sample=i, kind=kind, regret=loss[i], policy_linf=distance[i]
                    )
                )
            summary.append(
                dict(
                    h=h,
                    method=method,
                    sphere_mean=loss[1:-2].mean(),
                    sphere_sd=loss[1:-2].std(),
                    exact_attack=max(loss[-2:]),
                    max_policy_change=distance.max(),
                    source_gap=source_gap,
                    projection_error=error,
                )
            )
    save_csv(folder / "shaping.csv", rows)
    save_csv(folder / "attack.csv", summary)
    save_arrays(folder / "model.npz", P=P, R=R, potentials=f, direction=v, rho=rho)
    plt = pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.1), layout="constrained")
    for ax, h in zip(axes, [0.0, 0.9]):
        for k, name in enumerate(["raw", "canonical"]):
            z = [
                r["regret"]
                for r in rows
                if r["method"] == name and r["h"] == h and r["kind"] == "sphere"
            ]
            if np.ptp(z) > 1.0e-9:
                violin = ax.violinplot(z, [k], widths=0.6, showmedians=True)
                violin["bodies"][0].set_facecolor(COLORS[k])
            else:
                ax.hlines(np.mean(z), k - 0.26, k + 0.26, lw=3, color=COLORS[k])
            attack = next(r["exact_attack"] for r in summary if r["method"] == name and r["h"] == h)
            ax.scatter([k], [attack], marker="D", color="#162c4b", label="Worst" if not k else None)
        ax.set(
            title="A  Source" if not h else "B  Target",
            ylabel="Regret on original truth",
            xticks=[0, 1],
            xticklabels=["Shaped", "Canonical"],
            xlim=(-0.6, 1.6),
        )
    axes[0].set_ylim(axes[1].get_ylim())
    axes[1].legend()
    save_fig(fig, folder / "shaping")
