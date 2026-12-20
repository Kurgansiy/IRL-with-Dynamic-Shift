"""Reproduce the small-shift routing calculation in the cubic-excess appendix."""

from decimal import Decimal, localcontext

import numpy as np

from shift.tabular import Routing


def softplus(x):
    return (1 + x.exp()).ln()


def logistic(x):
    return 1 / (1 + (-x).exp())


def bernoulli_kl(x, y):
    """KL from logit x to logit y."""
    return logistic(x) * (x - y) + softplus(y) - softplus(x)


def routing_geometry():
    """Shared double-precision geometry for the decimal KL comparisons."""
    model = Routing()
    expert = model.optimum(model.truth(), 0.0)
    rho, _, gram, potential = model.geometry(expert)
    r_ls = model.recover(expert)["ls"].ravel()
    slack = model.budget**2 - rho @ (r_ls**2)
    contrast = np.array([0.0, -1.0, 1.0])
    spread = np.sqrt(slack * (contrast @ np.linalg.solve(gram, contrast)))
    hub = model.occupancy(expert, 0.0)[0].sum()

    return tuple(Decimal(str(x)) for x in (
        expert[0, 1], model.gamma * (contrast @ potential) / model.temp,
        model.gamma * spread / model.temp, model.temp * hub))


def routing_rows():
    """Compute the source geometry once, then evaluate small KL gaps in decimal."""
    with localcontext() as ctx:
        ctx.prec = 50
        p, slope, a, weight = routing_geometry()
        log_odds = (p / (1 - p)).ln()
        correction = (1 - 2 * p) * a**2 / 6
        cubic = weight * p * (1 - p) * a * abs(correction)

        def excess(delta, offset):
            center = log_odds + slope * delta
            radius = a * abs(delta)
            low, high = center - radius, center + radius
            opt = (softplus(high) - softplus(low)) / (2 * radius)
            opt_logit = (opt / (1 - opt)).ln()
            actual = center + offset
            loss = max(bernoulli_kl(actual, low), bernoulli_kl(actual, high))
            return weight * (loss - bernoulli_kl(opt_logit, low))

        rows = []
        for i in (2, 3, 4, 5):
            h = Decimal(10) ** (-i)
            adjust = correction * h**2
            fixed = max(excess(d, 3 * adjust / 4) for d in (h, -h, h / 2, -h / 2))
            rows.append((h, excess(h, 0) / h**3, excess(h, adjust) / h**4, fixed / h**3))
        return cubic, rows


if __name__ == "__main__":
    coefficient, values = routing_rows()
    print(f"Predicted cubic constants: LS {coefficient:.10f}, unrestricted {coefficient / 4:.10f}")
    print("       h      LS/h^3   corrected/h^4    four shifts/h^3")
    for shift, ls, corrected, universal in values:
        print(f"{shift:8.5f}  {ls:10.8f}      {corrected:10.8f}         {universal:10.8f}")
