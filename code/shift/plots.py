"""Publication figures from the same rows written to CSV."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullLocator

NAMES = {"routing": "Routing", "compact": "Compact", "gaussian": "Gaussian"}
COLORS = {"ls": "#00786D", "log": "#C45518", "minimax": "#192D4D"}
LABELS = {"ls": "Least squares", "log": "Log policy / BC", "minimax": "Minimax oracle"}


def style(method):
    return dict(color=COLORS[method], lw=1.7 if method == "minimax" else 2.5,
                ls=(0, (3, 2)) if method == "minimax" else "-")


def curve(ax, rows, method, xkey, ykey, scale=1000.):
    x, y = zip(*[(r[xkey], r[ykey]) for r in rows if r["method"] == method])
    ax.plot(x, np.array(y)*scale, **style(method))


def panels(names, titles, width):
    fig, axes = plt.subplots(len(names), len(titles), figsize=(width, 2.32*len(names)+0.75),
                             layout="constrained", squeeze=False)
    for i, name in enumerate(names):
        for j, ax in enumerate(axes[i]):
            ax.grid(axis="y", color="#DDE4E9", lw=0.75)
            ax.set_axisbelow(True)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#B7C4CA")
            ax.tick_params(axis="y", length=0)
            ax.tick_params(axis="x", length=3, color="#A9B7C2")
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            if i == 0:
                ax.set_title(titles[j], fontsize=12, weight="bold", pad=8)
            if j == 0:
                ax.set_ylabel(NAMES[name], fontsize=12, weight="bold", labelpad=7)
    handles = [Line2D([], [], label=LABELS[m], **style(m)) for m in LABELS]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    return fig, axes


def save(fig, folder, stem):
    fig.savefig(folder / f"{stem}.png", dpi=170)
    fig.savefig(folder / f"{stem}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def plot_results(out, sweep, slices, summary, shift):
    mpl.rcParams.update({"font.size": 10.5, "text.color": "#192D4D",
                         "axes.labelcolor": "#192D4D", "axes.titlecolor": "#192D4D",
                         "pdf.fonttype": 42, "xtick.color": "#435669", "ytick.color": "#435669"})
    names = [name for name in NAMES if any(r["model"] == name for r in sweep)]
    titles = ["Fixed reward", "Worst case", f"Estimated policy  ({shift:+g})"]
    fig, axes = panels(names, titles, 10.2)
    for i, name in enumerate(names):
        rows = [r for r in sweep if r["model"] == name]
        fixed, worst, learning = axes[i]
        for method in ("log", "ls"):
            curve(fixed, rows, method, "shift", "fixed")
            estimated = [r for r in summary if r["model"] == name and r["metric"] == "fixed"
                         and r["method"] == method]
            n = np.array([r["n"] for r in estimated])
            avg, se = (1000*np.array([r[key] for r in estimated]) for key in ("mean", "se"))
            learning.errorbar(n, avg, yerr=se, marker="o", ms=4, capsize=3, **style(method))
        for method in ("log", "ls", "minimax"):
            curve(worst, rows, method, "shift", "worst")
        learning.set_xscale("log", base=2)
        learning.set_yscale("log")
        learning.yaxis.set_minor_locator(NullLocator())
        learning.yaxis.set_major_locator(mpl.ticker.LogLocator(base=10, subs=[1, 2, 5]))
        learning.yaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:g}"))
        ticks = n[::max(1, int(np.ceil(len(n)/3)))]
        learning.set_xticks(ticks, labels=[f"{x:,}" for x in ticks])
        for ax in (fixed, worst):
            ax.set_xticks([-0.5, -0.25, 0, 0.25, 0.5], ["−.5", "−.25", "0", ".25", ".5"])
            ax.set_ylim(bottom=0)
        if i == len(names)-1:
            fixed.set_xlabel(r"Dynamics shift $\delta$")
            worst.set_xlabel(r"Dynamics shift $\delta$")
            learning.set_xlabel("Trajectory length")
    fig.suptitle(r"Normalized regret $\times\,10^3$", fontsize=13)
    save(fig, out, "transfer")

    fig, axes = panels(names, [rf"Reward slice at $\delta={shift:+g}$",
                             r"Worst case divided by $\delta^2$"], 8.2)
    for i, name in enumerate(names):
        reward, local = axes[i]
        rows = [r for r in slices if r["model"] == name]
        scaled = [dict(r, scaled=r["worst"]/r["shift"]**2)
                  for r in sweep if r["model"] == name and 0 < r["shift"] <= 0.5]
        for method in ("log", "ls", "minimax"):
            curve(reward, rows, method, "weight", "regret")
            curve(local, scaled, method, "shift", "scaled", scale=1.)
        reward.set_ylim(bottom=0)
        local.set_xscale("log")
        local.set_xticks([0.001, 0.01, 0.1, 0.5], ["0.001", "0.01", "0.1", "0.5"])
        local.xaxis.set_minor_locator(NullLocator())
        if i == len(names)-1:
            reward.set_xlabel(r"Endpoint weight $t$  (regret $\times\,10^3$)")
            local.set_xlabel(r"Positive shift $\delta$")
    save(fig, out, "diagnostics")
