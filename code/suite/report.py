"""Aggregate completed trials only. All plots also have machine-readable inputs."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from shift.online import adaptive_constant, critical_ratio, folded

from .common import COLORS, pyplot, save_csv, save_fig, writing


def merge(folders, name, out):
    frame = pd.concat([pd.read_csv(f / name) for f in folders], ignore_index=True)
    with writing(out / name) as handle:
        frame.to_csv(handle, index=False)
    return frame


def phases(folders, out):
    plt = pyplot()
    data = merge(folders, "risks.csv", out)
    search = merge(folders, "search.csv", out)
    nmax = data.n.max()
    fig, ax = plt.subplots(1, 3, figsize=(11.8, 3.3), layout="constrained")
    # Normalized curves at the largest horizon, including every model.
    for subset, a, label in [
        ("fixed", ax[0], "A  Price of omitting correction"),
        ("adaptive", ax[1], "B  Adaptive transfer"),
    ]:
        d = data[(data.grid == subset) & (data.n == nmax)]
        a.set_title(label)
        if subset == "fixed":
            x = np.geomspace(0.04, 125, 501)
            a.scatter(d.x, d.fixed_ls / d.fixed_corrected, s=10, alpha=0.35, color=COLORS[0])
            a.plot(x, (1 + x) / (1 + x / 4), color=COLORS[1], label="Asymptotic")
            a.set(xscale="log", xlabel=r"$N h^3 |\beta_D| / V$", ylabel="LS / corrected LS")
        else:
            x = np.linspace(0, max(4, d.r.max()), 201)
            a.scatter(d.r, d.adaptive_tuned / d.scale, s=10, alpha=0.3, color=COLORS[0])
            a.scatter(d.r, d.adaptive_target / d.scale, marker="x", color=COLORS[2], alpha=0.35)
            a.plot(x, [adaptive_constant(z)[1] for z in x], color=COLORS[1], label="IRL limit")
            a.axhline(folded(0), ls="--", color=COLORS[2], label="Target limit")
            a.axvline(critical_ratio(), color="0.45", ls=":")
            a.set(xlabel=r"$r=\sqrt{N}h^2|\beta_D|/\sigma$", ylabel=r"Risk / $(h\sigma/\sqrt{N})$")
        a.legend(fontsize=8)
    held = search[search.selected & (search.n == nmax)]
    picks = held.loc[held.groupby(["model", "r"]).test.idxmax()]
    ax[2].scatter(picks.r, picks.weight, alpha=0.32, s=12, color=COLORS[0], label="Split-sample fit")
    x = np.linspace(0.01, max(4.0, picks.r.max()), 220)
    ax[2].plot(x, [adaptive_constant(z)[0] / z for z in x], color=COLORS[1], label="Asymptotic")
    ax[2].axvline(critical_ratio(), ls=":", color="0.45")
    ax[2].set(title="C  Optimal correction", xlabel=r"$r$", ylabel="Fraction of endpoint correction")
    ax[2].legend(fontsize=8)
    fig.suptitle(f"Individual MDPs at N = {nmax:,}", fontsize=11)
    save_fig(fig, out / "collapse")
    idx = search[search.selected].groupby(["model", "n", "r"]).test.idxmax()
    selected = search.loc[idx]
    with writing(out / "active.csv") as f:
        selected.to_csv(f, index=False)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), layout="constrained")
    for n, group in selected.groupby("n"):
        if n not in [nmax, data.n.min()]:
            continue
        axes[0].scatter(group.r, group.t.abs(), alpha=0.55, label=f"N = {n:,}")
        axes[1].scatter(group.r, group.test, alpha=0.55, label=f"N = {n:,}")
    for a, name in zip(axes, ["A  Worst held-out shift |δ| / h", "B  Held-out normalized risk"]):
        a.set(title=name, xlabel="Signal-to-noise ratio r")
        a.axvline(critical_ratio(), ls=":", color="0.45")
        a.legend()
    save_fig(fig, out / "active")
    absolute = data[data.grid == "absolute"]
    fig, axes = plt.subplots(2, 2, figsize=(8, 6), layout="constrained")
    for i, setting in enumerate(("fixed", "adaptive")):
        for j, (u, v) in enumerate([("bc", "ls"), ("ls", "target")]):
            a = axes[i, j]
            z = absolute.copy()
            z["ratio"] = np.log10(z[f"{setting}_{u}"] / z[f"{setting}_{v}"])
            p = z.pivot_table(index="h", columns="n", values="ratio", aggfunc="median")
            x, y = np.log10(p.columns.values), np.log10(p.index.values)
            im = a.pcolormesh(x, y, p.values, cmap="coolwarm", vmin=-1, vmax=1, shading="nearest")
            # Unit coefficients show exponent references, not estimated boundaries.
            a.plot(x, -x * (0.5 if not j else (1 / 3 if not i else 0.25)), "k--", lw=1)
            a.set(
                ylim=(y.min() - 0.12, y.max() + 0.12),
                xlabel="log₁₀ N",
                ylabel="log₁₀ h",
                title=f"{setting.title()}     {u.upper()} / {v.upper()}",
            )
    fig.colorbar(im, ax=axes, label="Median log₁₀ risk ratio")
    save_fig(fig, out / "regimes")


def coverage(folders, out):
    plt = pyplot()
    d = merge(folders, "coverage.csv", out)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.25), layout="constrained")
    for a, kind, y, title in zip(
        axes,
        ["single", "simultaneous", "single"],
        ["coverage", "coverage", "ks"],
        ["A  One target", "B  Five targets", "C  Kolmogorov distance"],
    ):
        keep = d[(d.level == 0.95) & (d.coverage_set == kind)]
        for k, (name, g) in enumerate(keep.groupby("method")):
            f = g.groupby("n")[y].mean()
            a.plot(f.index, f.values, ".-", label=name, color=COLORS[k])
        if y == "coverage":
            a.axhline(0.95, color="0.35", ls="--")
            a.set_ylim(0, 1.04)
        a.set(title=title, xscale="log", ylabel=y, xlabel="Trajectory length")
        a.legend(fontsize=8)
    save_fig(fig, out / "inference")


def roads(folder):
    plt = pyplot()
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize, TwoSlopeNorm

    d = pd.read_csv(folder / "roads.csv")
    stats, ranking = [], []
    for h, scene in d.groupby("h"):
        for method in ("population_bc", "population_ls", "oracle", "bc", "anchor", "ls", "target"):
            x = scene[method + "_worst"]
            stats.append(
                dict(
                    h=h,
                    method=method,
                    targets=len(scene),
                    fixed_mean=scene[method + "_fixed"].mean(),
                    worst_mean=x.mean(),
                    excess_mean=(x - scene.oracle_worst).mean(),
                    maximum=x.max(),
                    cvar95=x.nlargest(int(np.ceil(len(x) * 0.05))).mean(),
                )
            )
        k = int(np.ceil(len(scene) * 0.1))
        top = set(scene.oracle_worst.nlargest(k).index)
        for name in ["K", "frequency", "stationary", "betweenness"]:
            score = scene[name]
            rho = (
                spearmanr(score, scene.oracle_worst).statistic
                if min(score.nunique(), scene.oracle_worst.nunique()) > 1
                else np.nan
            )
            ranking.append(
                dict(
                    h=h,
                    method=name,
                    spearman=rho,
                    recall10=len(top.intersection(score.nlargest(k).index)) / k,
                )
            )
    save_csv(folder / "summary.csv", stats)
    save_csv(folder / "ranking.csv", ranking)
    with np.load(folder / "graph.npz") as data:
        s, t, xy = data["s"], data["t"], data["xy"]
    small = d[d.h == d.h.min()]
    large = d[d.h == d.h.max()]
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.3), layout="constrained")
    for a, g in zip(ax, [small, large]):
        x = g.K * g.h**2
        a.scatter(x, g.oracle_worst, c=COLORS[0], s=12, alpha=0.6)
        cap = max(1.0e-14, x.max(), g.oracle_worst.max())
        a.plot([0, cap], [0, cap], ls="--", color=COLORS[1])
        a.set(title=f"Delay increase {g.h.iloc[0]:g}", xlabel="Predicted K h²", ylabel="Oracle regret")
    save_fig(fig, folder / "prediction")
    if not np.isfinite(xy).all():
        return
    seg = xy[np.stack([s, t], axis=1)]
    # Offset directed lanes perpendicular to the link to reveal both directions.
    diff = np.diff(seg, axis=1)[:, 0]
    offsets = np.stack([-diff[:, 1], diff[:, 0]], axis=1)
    offsets *= (
        0.0016 * np.ptp(xy, axis=0).max() / np.maximum(1e-10, np.linalg.norm(diff, axis=1))[:, None]
    )
    lanes = seg + offsets[:, None, :]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.4), layout="constrained")
    value = small.oracle_worst / small.h**2
    cap = max(np.quantile(value, 0.97), np.quantile(small.K, 0.97), 1.0e-12)
    for j, (a, g, z, label) in enumerate(
        zip(
            axes,
            [small, small, large],
            [small.K, value, large.bc_worst - large.ls_worst],
            ["A  Predicted K", "B  Minimax regret / h²", "C  BC minus LS regret"],
        )
    ):
        a.add_collection(LineCollection(seg, colors="#d9e1e7", linewidths=0.55))
        order = np.argsort(np.abs(z.values))
        edges = g.edge.values[order]
        cmap = "viridis" if j < 2 else "RdBu"
        lim = max(np.quantile(np.abs(z), 0.97), 1.0e-12)
        norm = Normalize(0, cap) if j < 2 else TwoSlopeNorm(0, -lim, lim)
        col = LineCollection(lanes[edges], cmap=cmap, norm=norm, linewidths=1.15)
        col.set_array(z.values[order])
        a.add_collection(col)
        a.autoscale()
        a.set_aspect("equal")
        a.axis("off")
        a.set_title(label, fontsize=10)
        fig.colorbar(
            col,
            ax=a,
            orientation="horizontal",
            shrink=0.85,
            pad=0.02,
            extend="max" if j < 2 else "both",
        )
    save_fig(fig, folder / "risk_map")
