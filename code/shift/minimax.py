"""Algorithm 1 for a finite MDP, using the finite oracle in Appendix A.13."""

from dataclasses import dataclass
from itertools import product
from math import ceil, sqrt

import numpy as np


@dataclass(frozen=True)
class MinimaxResult:
    reward: np.ndarray          # Source-compatible R(u_j) with the smallest certificate
    last_reward: np.ndarray     # R(u_T), which need not have the smallest gap
    lower: np.ndarray           # Lower bounds on the minimax value before each update
    certificates: np.ndarray    # Upper bounds on the excess of each planned reward
    rank: int
    directions: int

    @property
    def best_step(self):
        return int(self.certificates.argmin())

    @property
    def certificate(self):
        return float(self.certificates[self.best_step])


def _basis(Q, nu, gamma, Y):
    """Remove directions equal to target shaping on reachable state-action pairs."""
    n, actions, _ = Q.shape
    reachable = nu > 0
    while True:
        updated = reachable | (Q[reachable] > 0).any(axis=(0, 1))
        if np.array_equal(updated, reachable):
            break
        reachable = updated
    B = (np.eye(n)[:, None] - gamma * Q)[reachable, :, :][:, :, reachable]
    B = B.reshape(-1, reachable.sum())
    rows = Y[np.repeat(reachable, actions)]
    shaping, _ = np.linalg.qr(B, mode="reduced")
    residual = rows - shaping @ (shaping.T @ rows)
    _, sigma, vt = np.linalg.svd(residual, full_matrices=False)
    # Scale by the original matrix to handle a completely invisible shift.
    tol = 32 * np.finfo(float).eps * max(Y.shape) * np.linalg.norm(Y)
    return vt[sigma > tol].T


def _grid(rank, steps, max_directions):
    if rank == 1:
        return np.array([[-1.], [1.]])
    n = ceil(sqrt((rank - 1) * (steps + 1)))
    size = 2 * rank * (n + 1) ** (rank - 1)
    if size > max_directions:
        raise ValueError(f"Grid needs {size} points before deduplication at rank {rank}.")
    line = np.linspace(-1, 1, n + 1)
    faces = []
    for i in range(rank):
        for side in (-1., 1.):
            axes = [line] * rank
            axes[i] = [side]
            faces.extend(product(*axes))
    grid = np.unique(faces, axis=0)
    return grid / np.linalg.norm(grid, axis=1, keepdims=True)


def _source_geometry(P, Q, expert, rho, nu, gamma, temp, budget):
    """Validate the tabular experiment and compute LS and the potential ellipsoid."""
    P, Q, expert, rho, nu = (np.asarray(x, dtype=float) for x in (P, Q, expert, rho, nu))
    n, actions = expert.shape
    if (P.shape != (n, actions, n) or Q.shape != P.shape or
            rho.shape != expert.shape or nu.shape != (n,)):
        raise ValueError("Incompatible kernel, policy or distribution shapes.")
    if not 0 < gamma < 1 or not 0 < temp < np.inf or not 0 <= budget < np.inf:
        raise ValueError("Require 0 < gamma < 1, temp > 0 and budget >= 0.")
    for probs in (P, Q, expert, nu):
        if np.any(probs < 0) or not np.allclose(probs.sum(axis=-1), 1., rtol=0, atol=1e-10):
            raise ValueError("Each row must be a probability distribution.")
    if np.any(expert <= 0) or np.any(rho <= 0) or abs(rho.sum() - 1.) > 1e-10:
        raise ValueError("The expert and its stationary pair law must be positive.")
    stationary = (rho.ravel() @ P.reshape(-1, n))[:, None] * expert
    if not np.allclose(rho, stationary, rtol=1e-9, atol=1e-12):
        raise ValueError("rho is not the stationary source pair law.")

    B = (np.eye(n)[:, None] - gamma * P).reshape(-1, n)
    weights = rho.ravel()
    gram = B.T @ (weights[:, None] * B)
    log_reward = temp * np.log(expert.ravel())
    potential = -np.linalg.solve(gram, B.T @ (weights * log_reward))
    center = log_reward + B @ potential
    slack = budget**2 - weights @ center**2
    if slack < -1e-13 * budget**2:
        raise ValueError("The compatible reward set is empty.")
    eig, basis = np.linalg.eigh(gram)
    if eig[0] <= 0:
        raise ArithmeticError("The source Gram matrix is numerically singular.")
    root = (basis * np.sqrt(max(slack, 0.) / eig)) @ basis.T
    return P, Q, expert, nu, B, center, potential, root


def minimax_reward(P, Q, expert, rho, nu, *, gamma, temp, budget, steps,
                   max_directions=100_000):
    """Compute a minimax reward for known kernels of shape (states, actions, states).

    expert and rho are the positive source policy and its stationary pair law,
    both shaped (states, actions). nu is the initial target state law.
    Bounds account for grid and Bellman errors, subject to floating-point
    roundoff and the numerical rank decision in _basis.
    """
    if not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("Require integer steps >= 1.")
    P, Q, expert, nu, B, center, _, root = _source_geometry(
        P, Q, expert, rho, nu, gamma, temp, budget)
    n, actions = expert.shape
    # Stochastic row differences annihilate constants. Remove roundoff before
    # whitening, which can otherwise turn a tiny shift into a spurious extra
    # grid dimension when the constant potential is ill-conditioned.
    change = (Q - P).reshape(-1, n)
    change -= change.mean(axis=1, keepdims=True)
    Y = gamma * change @ root
    axes = _basis(Q, nu, gamma, Y)
    rank = axes.shape[1]
    if rank == 0:
        reward = center.reshape(n, actions)
        return MinimaxResult(reward, reward, np.zeros(steps), np.zeros(steps), 0, 0)

    grid = _grid(rank, steps, max_directions)
    s = np.linalg.norm(Y, axis=1).max()
    curvature = s**2 / (temp * (1 - gamma))
    mesh_error = 0. if rank == 1 else curvature / (steps + 1)
    scale = 1 + 2 * s * gamma / (temp * (1 - gamma)**2)
    residual_tol = min(1e-12, curvature / (4 * (steps + 1) * scale))
    tau = scale * residual_tol
    effect = Y @ axes
    compatible = B @ root @ axes
    kernel = Q.reshape(-1, n)

    def plan(u):
        # Subtract a common value offset to accelerate discounted iteration.
        reward = center + effect @ u
        value = np.zeros(n)
        for _ in range(100_000):
            scores = ((reward + gamma * (kernel @ value)) / temp).reshape(n, actions)
            log_z = np.logaddexp.reduce(scores, axis=1)
            updated = temp * log_z
            diff = updated - value
            offset = .5 * (diff.max() + diff.min())
            # The residual at value + offset/(1-gamma) is diff - offset.
            if np.abs(diff - offset).max() <= residual_tol:
                return (1 - gamma) * (nu @ value) + offset, np.exp(scores - log_z[:, None])
            value = updated - updated[0]
        raise ArithmeticError("Bellman residual tolerance was not reached.")

    values = np.array([plan(v)[0] for v in grid])
    lower = np.empty(steps)
    certificates = np.empty(steps)
    u = np.zeros(rank)
    best = np.inf
    for k in range(steps):
        phi, policy = plan(u)
        if k == 0:
            t = phi
        transition = (policy[:, :, None] * Q).sum(axis=1)
        state = np.linalg.solve(np.eye(n) - gamma * transition.T, (1 - gamma) * nu)
        gradient = (state[:, None] * policy).ravel() @ effect
        scores = values - t - (grid - u) @ gradient
        i = scores.argmax()
        lower[k] = t - phi - 2 * residual_tol
        certificates[k] = scores[i] + mesh_error + 2 * tau
        if certificates[k] < best:
            best = certificates[k]
            best_u = u.copy()
        eta = 2 / (k + 2)
        u += eta * (grid[i] - u)
        t += eta * (values[i] - t)
    return MinimaxResult((center + compatible @ best_u).reshape(n, actions),
                         (center + compatible @ u).reshape(n, actions),
                         lower, certificates, rank, len(grid))
