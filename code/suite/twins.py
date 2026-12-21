"""Two indistinguishable experts. Sweep their intentions and the target dynamics."""

import numpy as np
from scipy.special import rel_entr

from shift.tabular import Routing, minimax_coin

from .common import COLORS, pyplot, save_csv, save_fig, writing


def example():
    m = Routing(gamma=0.95, routing=0.9, reset=0.5, budget=1.55)
    choice, destination = np.zeros((2, 3, 2))
    choice[0, 1] = np.log(9)
    destination[2] = np.log(9) * (1 - m.gamma * (1 - m.reset)) / (m.gamma * m.routing)
    return m, choice, destination


def run(folder, smoke=False):
    m, choice, goal = example()
    pi = m.optimum(choice, 0)
    np.testing.assert_allclose(pi, m.optimum(goal, 0), atol=1e-13)
    rho = m.stationary(pi)
    assert max(np.sum(rho * r * r) for r in (choice, goal)) < m.budget**2
    base = m.recover(pi)
    ends = m.endpoints(pi)
    methods = ["BC", "Anchor", "LS", "Pair center", "Ball center"]
    n = 21 if smoke else 101
    grid = np.linspace(0, 1, n)
    scores = np.empty((len(methods), n, n))
    paths, sweep = [], []
    for j, t in enumerate(grid):
        delta = -2 * m.routing * t
        q = m.optimum(choice, delta)
        r = m.optimum(goal, delta)
        pair = q.copy()
        z = minimax_coin(q[0, 1], r[0, 1])
        pair[0] = [1 - z, z]
        policies = [
            pi,
            m.optimum(base["anchor"], delta),
            m.optimum(base["ls"], delta),
            pair,
            m.minimax(ends, delta),
        ]
        targets = [m.optimum(e, delta) for e in ends]
        goals = np.array([m.optimum((1 - a) * choice + a * goal, delta) for a in grid])
        for k, (name, p) in enumerate(zip(methods, policies)):
            # Output per visit to the junction. Outlet policies are uniform.
            kl = rel_entr(p[0], goals[:, 0]).sum(1)
            scores[k, :, j] = kl
            ball = max(rel_entr(p[0], target[0]).sum() for target in targets)
            paths.append(
                dict(
                    method=name,
                    swap=t,
                    delta=delta,
                    left=p[0, 1],
                    expert_A=q[0, 1],
                    expert_B=r[0, 1],
                    regret_A=kl[0],
                    regret_B=kl[-1],
                    pair_worst=max(kl[0], kl[-1]),
                    ball_worst=ball,
                )
            )
            sweep.extend(
                dict(method=name, swap=t, goal_weight=a, regret=loss) for a, loss in zip(grid, kl)
            )
    save_csv(folder / "junction.csv", paths)
    save_csv(folder / "intentions.csv", sweep)
    plot(folder, methods, paths, scores)
    demo(folder, methods, paths)


def plot(folder, methods, paths, scores):
    plt = pyplot()
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.1), layout="constrained")
    for k, label in enumerate(["A  Original junction", "B  Rewired junction"]):
        ax = axes[k]
        ax.set_title(label)
        ax.set(xlim=(-1.5, 1.5), ylim=(-1.2, 1.5))
        ax.axis("off")
        for j, x in enumerate((-1, 1)):
            color = COLORS[0 if j == k else 2]
            ax.annotate("", (x, 0.65), (0, -0.6), arrowprops=dict(arrowstyle="-|>", lw=3, color=color))
            ax.text(
                x,
                0.95,
                "Park" if j == k else "Bay",
                ha="center",
                color="white",
                bbox=dict(facecolor=color, edgecolor="none", boxstyle="round,pad=.5"),
            )
            ax.text(0.82 * x, -0.25, ("Left" if j == 0 else "Right"), ha="center")
        ax.text(
            0, -0.85, "Left choices   90% / " + ("90%" if k == 0 else "10%"), ha="center", weight="bold"
        )
    ax = axes[2]
    ax.set_title("C  What transfers?")
    ax.set(xlabel="Fraction of swap", ylabel="Probability of left", ylim=(0, 1))
    rows = [r for r in paths if r["method"] == "LS"]
    x = [r["swap"] for r in rows]
    for key, label, color in [
        ("expert_A", "A / BC", COLORS[1]),
        ("expert_B", "B", COLORS[2]),
        ("left", "LS", COLORS[0]),
    ]:
        ax.plot(x, [r[key] for r in rows], label=label, color=color, lw=2)
    ax.plot(
        x,
        [r["left"] for r in paths if r["method"] == "Pair center"],
        "k--",
        label="Pair center",
        lw=1.1,
    )
    ax.legend(fontsize=8, ncol=2, loc="lower left")
    save_fig(fig, folder / "twins")
    fig, axes = plt.subplots(1, len(methods), figsize=(12, 2.7), sharey=True, layout="constrained")
    for k, ax in enumerate(axes):
        im = ax.imshow(
            scores[k],
            origin="lower",
            extent=(0, 1, 0, 1),
            aspect="auto",
            vmin=0,
            vmax=scores.max(),
            cmap="magma_r",
        )
        ax.set(title=methods[k], xlabel="Swap")
    axes[0].set_ylabel("Weight of destination")
    fig.colorbar(im, ax=axes, label="Regret per hub visit")
    save_fig(fig, folder / "sweep")


def demo(folder, methods, paths):
    """Static, offline slider using the computed grid. No external JS."""
    import json

    html = """<!doctype html><meta charset="utf-8"><title>Two intentions</title>
<style>body{font:18px system-ui;margin:6% auto;padding:0 5%;max-width:760px;color:#1c3250}
input{width:100%;accent-color:#106c70}table{width:100%;margin-top:2rem;border-spacing:0}
td,th{text-align:right;padding:.55rem;border-bottom:1px solid #dae2eb}td:first-child,th:first-child{text-align:left}
b,output{color:#106c70}small{display:block;margin-top:2rem}</style>
<h1>One trajectory, two intentions</h1>
A likes the left road. B likes the park. Both turned left 90% of the time before the roads changed.
<p>Swap the roads &nbsp; <output id="level"></output></p>
<input aria-label="Swap fraction" type="range" min="0" value="0" id="input">
<p id="experts"></p>
<table><thead><tr><th>Planner</th><th>Left</th><th>Regret A</th><th>Regret B</th><th>Worst in ball</th></tr></thead>
<tbody id="rows"></tbody></table>
<small>Exact soft control. Regret per junction visit. The two centers hedge against different sets of rewards.</small>
<script>const data=DATA;
const input=document.querySelector('#input');input.max=data.length-1;
function draw(){
 let d=data[input.value], pct=x=>(100*x).toFixed(2)+'%';
 document.querySelector('#level').value=pct(d[0].swap);
 document.querySelector('#experts').innerHTML='Left choices &nbsp; A <b>'+pct(d[0].expert_A)+'</b> &nbsp; B <b>'+pct(d[0].expert_B)+'</b>';
 document.querySelector('#rows').innerHTML=d.map(r=>'<tr><td>'+r.method+'</td><td>'+pct(r.left)+'</td>'+[r.regret_A,r.regret_B,r.ball_worst].map(x=>'<td>'+x.toFixed(4)+'</td>').join('')+'</tr>').join('');
}
input.oninput=draw;draw()</script>"""
    with writing(folder / "junction.html") as file:
        file.write(
            html.replace(
                "DATA",
                json.dumps([paths[i : i + len(methods)] for i in range(0, len(paths), len(methods))]),
            )
        )
