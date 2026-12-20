"""Reproduce the adaptive critical curve and the routing constants in Section 5."""

import argparse
from math import sqrt
from pathlib import Path

import numpy as np

from check_cubic import routing_geometry
from shift.online import adaptive_constant, critical_ratio, folded
from shift.tabular import Routing


def routing_constants():
    model = Routing()
    expert = model.optimum(model.truth(), 0.)
    m = model.occupancy(expert, 0.).sum(axis=1)
    mu = model.stationary(expert).sum(axis=1)
    p, _, a, w = map(float, routing_geometry())
    V = .5 * model.temp * np.sum(m / mu)
    sigma = w * a * sqrt(p * (1 - p) / mu[0])
    beta = w * p * (1 - p) * (1 - 2*p) * a**3 / 6
    return V, sigma, beta


def plot(path):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    r0 = critical_ratio()
    r = np.unique(np.r_[np.linspace(0., 10., 201), r0])
    values = np.array([adaptive_constant(x)[1] for x in r])
    with mpl.rc_context({"pdf.fonttype": 42, "font.size": 8,
                         "text.color": "#192D4D", "axes.labelcolor": "#192D4D",
                         "xtick.color": "#435669", "ytick.color": "#435669"}):
        fig, ax = plt.subplots(figsize=(3.27, 1.72), layout="constrained")
        ax.set(xlim=(0, 10.), ylim=(.46, 2.8), yticks=[.8, 1.5, 2., 2.5],
               xticks=[0, 2, 4, 6, 8, 10],
               xlabel=r"Signal-to-noise ratio $r=c^2|\beta_D|/\sigma$",
               ylabel="Scaled risk")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#B7C4CA")
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=2)
        ax.grid(axis="y", color="#DFE7EA", lw=.55)
        ax.set_axisbelow(True)
        ax.plot(r, values, color="#00786D", lw=2.0)
        ax.axhline(folded(0.), ls=(0, (3, 2)), color="#192D4D", lw=1.15)
        ax.scatter([r0], [folded(0.)], s=13, color="#C45518", zorder=3)
        ax.annotate(r"$r_*=1.878$", xy=(r0, folded(0.)+.06), xytext=(.4, 1.75),
                    color="#A74718", arrowprops={"arrowstyle": "-", "lw": .8,
                                                 "color": "#C45518"})
        ax.text(6.9, 1.99, "IRL", color="#00786D", weight="bold", ha="right")
        ax.text(9.9, .96, "Target", ha="right", color="#192D4D", weight="bold")
        path.parent.mkdir(exist_ok=True, parents=True)
        fig.savefig(path, metadata={"CreationDate": None})
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, help="Optional figure path, e.g. runs/critical.pdf")
    args = parser.parse_args()
    v, sigma, beta = routing_constants()
    print(f"V = {v:.9f}, sigma = {sigma:.9f}, beta = {beta:.9f}")
    print(f"r_star = {critical_ratio():.9f}, c_star = {sqrt(critical_ratio()*sigma/abs(beta)):.8f}")
    print("    r     intercept     IRL / (c sigma)    Target / (c sigma)")
    for ratio in [.5, 1., critical_ratio(), 2., 4., 6., 10.]:
        intercept, value = adaptive_constant(ratio)
        print(f"{ratio:6.3f}     {intercept:9.6f}      {value:10.6f}           {folded(0.):10.6f}")
    if args.plot:
        plot(args.plot)
