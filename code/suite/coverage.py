"""Projected Gaussian diagnostics on paired online and half-count fits."""

from time import perf_counter

import numpy as np
from numba import njit
from scipy.special import expit, logsumexp, ndtr, softmax

from .common import save_arrays, save_csv, seed_for
from .renewal import Loss, family, half


@njit(cache=True)
def streaming(path, B, temp, floor, eta, step):
    # Same post-update PR convention as shift.online.online_ls.
    n = B.shape[1]
    m = B.shape[0] // n
    q = np.full((n, m), 1 / m)
    u, f = np.zeros(n * m), np.zeros(n)
    su, sf = np.zeros(n * m), np.zeros(n)
    for t in range(len(path)):
        x = path[t]
        s, i = x // m, x % m
        y = q[s, i]
        if y >= floor:
            z = temp * np.log(y)
        else:
            e = (y - floor) / floor
            z = temp * (np.log(floor) + 2 * e - np.expm1(e))
        u[x] += step[t] * (z - u[x])
        val = z
        for j in range(n):
            val += B[x, j] * f[j]
        for j in range(n):
            f[j] -= step[t] * B[x, j] * val
        for j in range(m):
            q[s, j] *= 1 - eta[t]
        q[s, i] += eta[t]
        su += u
        sf += f
    return (su + B @ sf) / len(path)


@njit(cache=True)
def generate(cdf, init, m, uniforms):
    state = np.searchsorted(init, uniforms[0])
    path = np.empty(len(uniforms) - 1, dtype=np.int64)
    for j in range(len(path)):
        i = np.searchsorted(cdf[state], uniforms[j + 1])
        path[j] = state * m + (i % m)
        state = i // m
    return path


def limit_cdf(x, ts, beta, sigma):
    """CDF of max_t |t| |t^2 beta - sigma Z| using a single shared normal."""
    t = np.abs(np.asarray(ts))
    x = np.asarray(x)[..., None]
    centers = t**2 * np.asarray(beta)[..., None]
    lo = (centers - x / t).max(-1)
    hi = (centers + x / t).min(-1)
    return np.maximum(0.0, ndtr(hi / sigma) - ndtr(lo / sigma))


def quantile(level, ts, beta, sigma):
    scale = max(abs(np.asarray(ts)))
    lo = np.zeros_like(sigma)
    hi = scale * (scale**2 * np.abs(beta) + 10 * sigma)
    for _ in range(45):
        mid = (lo + hi) / 2
        below = limit_cdf(mid, ts, beta, sigma) < level
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return hi


def run(folder, seed, n, repeats, index):
    m = family(index, seed)
    P = m.kernel()
    truth = m.geometry(m.pi)
    beta, sigma = truth["beta"][0], truth["sigma"][0]
    states, actions = m.pi.shape
    B = (np.eye(states)[:, None] - m.gamma * P).reshape(-1, states)
    cdf = (P.transpose(0, 2, 1) * m.pi[:, None, :]).reshape(states, -1).cumsum(axis=1)
    init = m.stationary(m.pi).cumsum()
    cdf[:, -1], init[-1] = 1.0, 1.0
    a, b = 0.75, 0.75 + np.log(np.log(n)) / np.log(n)
    if b >= 1:
        raise ValueError("The coverage experiment requires a longer trajectory")
    offset = int(np.ceil(4 * np.ceil(np.log(n)) ** (1 / a)))
    eta = 4.0 / (np.arange(n) + offset) ** a
    step = 2.0 / (np.arange(n) + offset) ** b
    floor = 0.0001
    if m.pi.min() <= floor:
        raise ValueError("Expert violates the prespecified positive floor")
    counts = np.zeros((repeats, states * actions), dtype=np.int64)
    online = np.empty_like(counts, dtype=float)
    rng = np.random.default_rng(seed_for(seed, index, n, "inference"))
    streaming(np.array([0]), B, m.temp, floor, eta, step)
    practical = np.empty_like(online)
    sa = 8.0 / (np.arange(n) + offset) ** 0.72
    sb = 5.0 / (np.arange(n) + offset) ** 0.78
    elapsed = practical_time = 0.0
    for i in range(repeats):
        path = generate(cdf, init, actions, rng.random(n + 1))
        counts[i] = np.bincount(path, minlength=states * actions)
        start = perf_counter()
        online[i] = streaming(path, B, m.temp, floor, eta, step)
        elapsed += perf_counter() - start
        start = perf_counter()
        practical[i] = streaming(path, B, m.temp, floor, sa, sb)
        practical_time += perf_counter() - start
    policy = half(counts.reshape(repeats, states, actions))
    start = perf_counter()
    fit = m.geometry(policy)
    batch_time = perf_counter() - start
    good = fit["sigma"] > 0
    # Empty fitted balls use a vacuous bound and are counted explicitly.
    sig = np.where(good, fit["sigma"], 1.0)
    rows, raw = [], {}
    ts = np.array([0.25, 0.5, 0.75, 1.0, 1.25])
    if max(ts) * n ** (-0.25) >= 1 - abs(m.q):
        raise ValueError("Inadmissible coverage shifts")
    for name, R, clock in [
        ("ttsa", online.reshape(policy.shape), elapsed),
        ("fixed_steps", practical.reshape(policy.shape), practical_time),
        ("batch", fit["ls"], batch_time),
    ]:
        logits = R / m.temp
        within = softmax(logits, axis=2)
        exit_soft = logsumexp(logits[:, 1:], axis=2)
        slope = (m.gamma / (1 - m.gamma * (1 - m.reset))) * (exit_soft @ (m.gates[1] - m.gates[0]))
        hub = logits[:, 0].reshape(repeats, 2, -1)
        base = np.diff(logsumexp(hub, axis=2), axis=1).ravel() + m.q * slope
        scaled = []
        for t in ts:
            d = t * n ** (-0.25)
            losses = Loss(m, truth, within, d)(base + d * slope)
            scaled.append(n**0.75 * losses.max(-1))
        scaled = np.array(scaled).T
        raw[name + "_scaled"] = scaled
        raw[name + "_reward"] = R
        rho = m.stationary(m.pi)[:, None] * m.pi
        err = ((R - truth["ls"]) ** 2 * rho).sum(axis=(1, 2))
        for label, cols in [("single", [3]), ("simultaneous", list(range(len(ts))))]:
            samples = scaled[:, cols].max(-1)
            cdf_values = limit_cdf(np.sort(samples), ts[cols], beta, sigma)
            grid = np.arange(1, repeats + 1) / repeats
            ks = max((grid - cdf_values).max(), (cdf_values - grid + 1 / repeats).max())
            for level in (0.9, 0.95, 0.99):
                q = quantile(level, ts[cols], fit["beta"], sig)
                q0 = float(quantile(level, ts[cols], beta, sigma))
                hit = (samples <= q) | ~good
                raw[f"{name}_{label}_{level}"] = np.where(good, q, np.inf)
                rows.append(
                    dict(
                        n=n,
                        model=index,
                        reps=repeats,
                        method=name,
                        coverage_set=label,
                        level=level,
                        coverage=hit.mean(),
                        oracle_coverage=(samples <= q0).mean(),
                        se=hit.std(ddof=1) / np.sqrt(repeats),
                        ks=ks,
                        oracle_quantile=q0,
                        finite_bound_mean=q[good].mean() / n**0.75 if good.any() else np.nan,
                        fallback_rate=(~good).mean(),
                        reward_mse=err.mean(),
                        bias_norm=np.linalg.norm(R.mean(0) - truth["ls"][0]),
                        projected_variance=n * np.var(base, ddof=1),
                        variance_limit=1
                        / (
                            m.stationary(m.pi)[0] * expit(truth["logit"][0]) * expit(-truth["logit"][0])
                        ),
                        beta=beta,
                        sigma=sigma,
                        seconds_per_fit=clock / repeats,
                        fast=0.72 if name == "fixed_steps" else a,
                        slow=0.78 if name == "fixed_steps" else b,
                        offset=offset,
                        floor=floor,
                    )
                )
    save_arrays(folder / "paths.npz", ts=ts, counts=counts, pi=m.pi, P=P, **raw)
    save_csv(folder / "coverage.csv", rows)
