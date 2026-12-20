"""Local two-reward Newton method (Section 4.5). No angular grid is used."""

from dataclasses import dataclass

import numpy as np

from .minimax import _source_geometry


@dataclass(frozen=True)
class NewtonResult:
    reward: np.ndarray             # Compatible mixture of the two source rewards
    policy: np.ndarray             # Soft optimum in the target, to Bellman tolerance
    endpoints: np.ndarray          # Two candidate least favorable source rewards
    weight: float                  # Probability of endpoints[0]
    residuals: np.ndarray          # Norm of normalized gradient, including initialization
    dual: float                    # Jensen lower bound on the population minimax value


def _geometry(kernel, pi, nu, Y, gamma, temp):
    """Return the state law, balance matrix and pullback of the return Hessian."""
    n, actions = pi.shape
    matrix = np.eye(n) - gamma * (pi[:, :, None] * kernel).sum(axis=1)
    mu = np.linalg.solve(matrix.T, (1 - gamma) * nu)
    mean = (pi[:, :, None] * Y.reshape(n, actions, -1)).sum(axis=1)
    value_derivative = np.linalg.solve(matrix, mean)
    residual = (Y + gamma * kernel.reshape(-1, n) @ value_derivative
                - np.repeat(value_derivative, actions, axis=0))
    d = (mu[:, None] * pi).ravel()
    return mu, matrix, residual.T @ (d[:, None] * residual) / temp


def _tilt(kernel, expert, direction, gamma, temp, delta, tol):
    """Plan for temp*log(expert) + delta*direction using the value divided by delta."""
    value = np.zeros(len(expert))
    for _ in range(100_000):
        scores = (direction + gamma * (kernel @ value)) / temp
        # Row shifts keep the exponential arguments nonpositive for either sign.
        pivot = (scores.max if delta > 0 else scores.min)(axis=1)
        diff = scores - pivot[:, None]
        scaled = delta * diff
        if scaled.min() > -.5:
            log_sum = np.log1p((expert * np.expm1(scaled)).sum(axis=1))
        else:
            log_sum = np.log((expert * np.exp(scaled)).sum(axis=1))
        updated = temp * (pivot + log_sum / delta)
        if np.max(np.abs(updated - value)) <= tol:
            relative_log = diff - (log_sum / delta)[:, None]
            return expert * np.exp(delta * relative_log), relative_log
        value = updated
    raise ArithmeticError("Scaled Bellman iteration failed to reach the requested tolerance.")


def _exp_remainder(t):
    """Stable evaluation of (exp(t)-1-t)/t**2, with the limit 1/2 at zero."""
    out = np.empty_like(t)
    tiny = np.abs(t) < 1.e-3
    u = t[tiny]
    out[tiny] = .5 + u * (1/6 + u * (1/24 + u * (1/120 + u / 720)))
    u = t[~tiny]
    out[~tiny] = (np.expm1(u) - u) / u**2
    return out


def _chart(q, pole, tangent):
    """Sphere coordinates, Jacobians and second derivatives of the two radial factors."""
    v, w = np.split(q[:-1], 2)
    p = .5 + q[-1]
    if not 0 < p < 1 or max(v @ v, w @ w) >= 1:
        raise ArithmeticError("Newton step left the two-pole chart. Use the global solver.")

    def unpack(z, sign):
        t = np.sqrt(1 - z @ z)
        point = sign * t * pole + tangent @ z
        jac = tangent - sign * np.outer(pole, z / t)
        second = -sign * (np.eye(len(z)) / t + np.outer(z, z) / t**3)
        return point, jac, second

    x, dx, d2x = unpack(v, 1.)
    y, dy, d2y = unpack(w, -1.)
    return x, y, p, dx, dy, d2x, d2y


def _pair(q, pole, tangent, plan, Q, Y, gamma, temp, delta):
    """Normalized objective, gradient and analytic Hessian in the sphere chart."""
    x, y, p, dx, dy, d2x, d2y = _chart(q, pole, tangent)
    m = p * x + (1 - p) * y
    pi, tilt, mu, _, Hm = plan(m)
    d = mu[:, None] * pi

    def compare(z):
        _, tilt_z, _, balance_z, Hz = plan(z)
        # t is the log policy ratio divided by delta. Avoid subtracting two
        # almost equal returns or two almost equal state-action occupancies.
        t = tilt_z - tilt
        loss = temp * np.sum(d * t**2 * _exp_remainder(delta * t))
        dpi = pi * (np.expm1(delta * t) / delta)
        dmu = np.linalg.solve(balance_z.T, gamma * np.einsum("sa,saj,s->j", dpi, Q, mu))
        pi_z = pi * np.exp(delta * t)
        dd = dmu[:, None] * pi_z + mu[:, None] * dpi
        return loss, Y.T @ dd.ravel(), Hz

    bx, ax, Hx = compare(x)
    by, ay, Hy = compare(y)
    gx, gy = p * ax, (1 - p) * ay
    grad = np.r_[dx.T @ gx, dy.T @ gy, bx - by]
    ell = x - y
    hxx = dx.T @ (p * Hx - p**2 * Hm) @ dx + (gx @ pole) * d2x
    hyy = dy.T @ ((1 - p) * Hy - (1 - p)**2 * Hm) @ dy + (gy @ pole) * d2y
    hxy = -p * (1 - p) * dx.T @ Hm @ dy
    hxp = dx.T @ (ax - p * Hm @ ell)
    hyp = dy.T @ (-ay - (1 - p) * Hm @ ell)
    hess = np.block([[hxx, hxy, hxp[:, None]],
                     [hxy.T, hyy, hyp[:, None]],
                     [hxp[None, :], hyp[None, :], np.array([[-ell @ Hm @ ell]])]])
    dual = delta**2 * (p * bx + (1 - p) * by)
    return grad, hess, dual, pi, x, y, p


def newton_reward(P, D, delta, expert, rho, nu, *, gamma, temp, budget,
                  steps=4, tolerance=1.e-12, bellman_tol=1.e-13):
    """Local solver for Q=P+delta*D at a simple, positive leading eigenvalue.

    P and D have shape (states, actions, states), expert and its stationary
    pair law rho have shape (states, actions), and nu is the target start law.
    Returns the final iterate. A small residual alone does not certify a
    global solution for a large shift. Use minimax_reward for general Q.
    """
    if (not isinstance(steps, (int, np.integer)) or steps < 0 or
            not np.isfinite(delta) or not 0 <= tolerance < np.inf or not 0 < bellman_tol < np.inf):
        raise ValueError("Invalid iteration count, shift or tolerance.")
    P, D = np.asarray(P, dtype=float), np.asarray(D, dtype=float)
    if P.shape != D.shape or not np.allclose(D.sum(axis=-1), 0., atol=1.e-12):
        raise ValueError("D must have the shape of P and zero row sums.")
    P, Q, expert, nu, B, center, potential, root = _source_geometry(
        P, P + delta * D, expert, rho, nu, gamma, temp, budget)
    n, actions = expert.shape
    Y = gamma * D.reshape(-1, n) @ root
    if delta == 0 or not Y.any():
        reward = center.reshape(n, actions)
        pi = expert.copy()
        if delta != 0:
            pi, _ = _tilt(Q, expert, gamma * (D @ potential), gamma, temp, delta, bellman_tol)
        return NewtonResult(reward, pi, np.stack([reward, reward]), .5, np.zeros(1), 0.)

    _, _, gram = _geometry(P, expert, nu, Y, gamma, temp)
    vals, axes = np.linalg.eigh(gram)
    if n < 2 or vals[-1] <= 0 or vals[-1] - vals[-2] <= 1e-10 * vals[-1]:
        raise ValueError("Newton requires a numerically simple, positive leading eigenvalue.")
    pole, tangent = axes[:, -1], axes[:, :-1]

    def plan(u):
        direction = gamma * (D @ (potential + root @ u))
        pi, tilt = _tilt(Q, expert, direction, gamma, temp, delta, bellman_tol)
        return pi, tilt, *_geometry(Q, pi, nu, Y, gamma, temp)

    q = np.zeros(2 * n - 1)
    residuals = []
    for k in range(steps + 1):
        grad, hess, dual, pi, x, y, p = _pair(
            q, pole, tangent, plan, Q, Y, gamma, temp, delta)
        if not np.isfinite(grad).all() or not np.isfinite(hess).all():
            raise ArithmeticError("Nonfinite Newton system. Use the global solver.")
        if np.linalg.eigvalsh(hess)[-1] >= 0:
            raise ArithmeticError("Loss of local concavity. Use the global solver.")
        residuals.append(np.linalg.norm(grad))
        if residuals[-1] <= tolerance or k == steps:
            break
        q -= np.linalg.solve(hess, grad)

    ends = (center + np.stack([x, y]) @ (B @ root).T).reshape(2, n, actions)
    reward = p * ends[0] + (1 - p) * ends[1]
    return NewtonResult(reward, pi, ends, float(p), np.array(residuals), float(dual))
