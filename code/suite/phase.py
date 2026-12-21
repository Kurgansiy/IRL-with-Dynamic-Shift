"""Finite-sample tests of the two critical regimes using actual Markov counts."""

from functools import lru_cache

import numpy as np

from shift.online import adaptive_constant, critical_ratio, folded

from .common import save_arrays, save_csv, seed_for
from .renewal import Loss, family, half, secant


@lru_cache(maxsize=1)
def _curve():
    # The only numerical interpolation is for the coefficient used by the learner.
    # The plotted theoretical optima and the empirical searches are independent.
    r = np.unique(np.r_[np.linspace(critical_ratio(), 6, 501), np.geomspace(6, 60, 150)])
    return r, np.array([adaptive_constant(x)[0] / x for x in r])


def weight(ratio):
    x, y = _curve()
    return np.interp(ratio, x, y, left=1.0, right=0.75)


def evaluate(m, truth, fit, policy, h, n, ts, ds=None):
    """Columns are Target, BC, LS, fixed correction and adaptive correction."""
    adj = h * h * fit["curvature"]
    rhat = np.sqrt(n) * h * h * np.abs(fit["beta"]) / np.maximum(fit["sigma"], 1.0e-20)
    tune = weight(rhat)
    fixed, adaptive, scan = [], [], []
    for t in ts:
        delta = t * h
        center = fit["logit"] + delta * fit["slope"]
        target = secant(center, fit["width"] * abs(delta))
        obj = Loss(m, truth, policy, delta)
        loss = obj(np.stack([target, fit["logit"], center, center + 0.75 * adj, center + tune * adj]))
        # Max after averaging for a fixed truth. Reversing this order changes the game.
        fixed.append(loss.mean(axis=1).max(-1))
        adaptive.append(loss.max(-1).mean(axis=1))
        if ds is not None:
            # Use separate trajectories to select and evaluate the empirical intercept.
            z = obj(center + ds[:, None] * adj).max(-1)
            cut = len(policy) // 2
            scan.append(np.stack([z[:, :cut].mean(1), z[:, cut:].mean(1)]))
    return np.array(fixed), np.array(adaptive), np.array(scan), tune


def run(folder, seed, index, sizes, repeats, resolution):
    m = family(index, seed)
    truth = m.geometry(m.pi)
    V, beta, sigma = [truth[k][0] for k in ("V", "beta", "sigma")]
    if not (sigma > 0 and abs(beta) > 1.0e-10):
        raise ValueError("Need a nonzero cubic coefficient")
    save_arrays(
        folder / "source.npz",
        pi=m.pi,
        P=m.kernel(),
        gamma=m.gamma,
        temp=m.temp,
        reset=m.reset,
        q=m.q,
        budget=m.budget,
    )
    # Always include both signs and the four analytical lower-bound tests.
    ts = np.linspace(-1, 1, resolution + 1)
    ds = np.linspace(0, 1.2, 13 if resolution == 4 else 61)
    ratios = (
        [0.8, 1.88, 4.0]
        if resolution == 4
        else [0.4, 0.8, 1.2, 1.6, 1.8, 1.87812367, 2.0, 2.3, 3.0, 4.0, 6.0, 9.0]
    )
    count = 4 if resolution == 4 else 12
    base_grid = np.geomspace(0.001, 0.45, count)
    rows, scans, by_shift = [], [], []
    for n in sizes:
        rng = np.random.default_rng(seed_for(seed, index, n, "counts"))
        counts = m.sample_counts(n, repeats, rng)
        save_arrays(folder / f"counts_{n}.npz", counts=counts)
        policy = half(counts)
        fit = m.geometry(policy)
        for axis, grid in [
            ("absolute", base_grid),
            ("fixed", (np.geomspace(0.04, 125, count) * V / (n * abs(beta))) ** (1 / 3)),
            ("adaptive", np.sqrt(np.array(ratios) * sigma / (abs(beta) * np.sqrt(n)))),
        ]:
            for j, h in enumerate(grid):
                if h >= 1 - abs(m.q):
                    continue
                search = axis == "adaptive"
                f, a, curve, tune = evaluate(m, truth, fit, policy, h, n, ts, ds if search else None)
                x = n * h**3 * abs(beta) / V
                r = np.sqrt(n) * h * h * abs(beta) / sigma
                intercept, value = adaptive_constant(r)
                scale = h * sigma / np.sqrt(n)
                row = dict(
                    model=index,
                    states=len(m.pi),
                    actions=m.pi.shape[1],
                    n=n,
                    repeats=repeats,
                    grid=axis,
                    point=j,
                    h=h,
                    V=V,
                    beta=beta,
                    sigma=sigma,
                    x=x,
                    r=r,
                    theory_ratio=(1 + x) / (1 + x / 4),
                    theory_target=folded(0.0),
                    theory_adaptive=value,
                    theory_weight=intercept / r,
                    mean_weight=tune.mean(),
                    fallback_rate=(fit["slack"] <= 0).mean(),
                    scale=scale,
                )
                for k, key in enumerate(["target", "bc", "ls", "corrected", "tuned"]):
                    row["fixed_" + key] = f[:, k].max()
                    row["adaptive_" + key] = a[:, k].max()
                for t, fv, av in zip(ts, f, a):
                    by_shift.append(
                        dict(
                            model=index,
                            n=n,
                            grid=axis,
                            point=j,
                            h=h,
                            t=t,
                            **{
                                key: val
                                for key, val in zip(
                                    [
                                        "fixed_target",
                                        "fixed_bc",
                                        "fixed_ls",
                                        "fixed_corrected",
                                        "fixed_tuned",
                                        "adaptive_target",
                                        "adaptive_bc",
                                        "adaptive_ls",
                                        "adaptive_corrected",
                                        "adaptive_tuned",
                                    ],
                                    [*fv, *av],
                                )
                            },
                        )
                    )
                rows.append(row)
                if search:
                    train, test = curve[:, 0], curve[:, 1]
                    best = train.max(0).argmin()
                    for t, train_row, test_row in zip(ts, train, test):
                        scans.extend(
                            dict(
                                model=index,
                                n=n,
                                r=r,
                                t=t,
                                weight=w,
                                train=u / scale,
                                test=v / scale,
                                selected=(k == best),
                            )
                            for k, (w, u, v) in enumerate(zip(ds, train_row, test_row))
                        )
    save_csv(folder / "risks.csv", rows)
    save_csv(folder / "search.csv", scans)
    save_csv(folder / "by_shift.csv", by_shift)
