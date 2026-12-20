"""Fit on source data only. The evaluation oracle has private access to truth."""

from dataclasses import dataclass

import numpy as np


def transfer(model, source_policy, shift):
    """The only inputs used by the three transfer rules are the dynamics and policy."""
    return {method: model.optimum(reward, shift)
            for method, reward in model.recover(source_policy).items()}


@dataclass
class Evaluation:
    """All references stay fixed across sample sizes and replications."""

    model: object
    expert: object
    shift: float

    def __post_init__(self):
        self.endpoints = self.model.endpoints(self.expert)
        self.oracles = [self.model.optimum(r, self.shift) for r in self.endpoints]
        self.optimal = self.model.optimum(self.model.truth(), self.shift)
        self.minimax = self.model.minimax(self.endpoints, self.shift)
        self.radius = max(self.loss(self.minimax, pi) for pi in self.oracles)

    def loss(self, candidate, optimum):
        loss = self.model.regret(candidate, optimum, self.shift)
        if not np.isfinite(loss) or loss < -1e-12:
            raise ArithmeticError(f"Invalid regret {loss}.")
        return max(0., float(loss))

    def score(self, pi):
        left, right = [self.loss(pi, oracle) for oracle in self.oracles]
        worst = max(left, right)
        return dict(fixed=self.loss(pi, self.optimal), left=left, right=right,
                    worst=worst, excess=worst - self.radius,
                    log_control=self.loss(pi, self.expert))


def population(model, expert, shifts):
    rows = []
    for shift in shifts:
        target = Evaluation(model, expert, float(shift))
        policies = transfer(model, expert, shift)
        policies["minimax"] = target.minimax
        for method, pi in policies.items():
            rows.append(dict(model=model.name, shift=shift, method=method,
                             **target.score(pi)))
    return rows


def compatible_sweep(target):
    """A slice through indistinguishable rewards, parametrized by endpoint weight."""
    model, shift = target.model, target.shift
    policies = transfer(model, target.expert, shift)
    policies["minimax"] = target.minimax
    left, right = target.endpoints
    rows = []
    for weight in np.linspace(0., 1., 101):
        oracle = model.optimum(left * (1 - weight) + right * weight, shift)
        for method, pi in policies.items():
            rows.append(dict(model=model.name, shift=shift, weight=weight,
                             method=method, regret=target.loss(pi, oracle)))
    return rows


def sampling(target, sizes, repeats, seed):
    """Paired comparisons on nested prefixes of a single trajectory per replica."""
    rows = []
    model = target.model
    for rep in range(repeats):
        rng = np.random.default_rng([seed, rep])
        data = model.sample(target.expert, max(sizes), rng)
        for n in sizes:
            fitted = model.fit(data[:n])
            policies = transfer(model, fitted, target.shift)
            for method, pi in policies.items():
                rows.append(dict(model=model.name, shift=target.shift, n=n, rep=rep,
                                 method=method, **target.score(pi)))
    return rows


def summarize(rows):
    """Estimate paired uncertainty without treating the methods as independent."""
    groups = {}
    for row in rows:
        key = (row["model"], row["shift"], row["n"])
        groups.setdefault(key, {}).setdefault(row["method"], []).append(row)

    estimates = []
    for (name, shift, n), methods in groups.items():
        for metric in ("fixed", "worst", "excess", "log_control"):
            values = {m: np.array([x[metric] for x in data]) for m, data in methods.items()}
            values["log_minus_ls"] = values["log"] - values["ls"]
            for method, x in values.items():
                estimates.append(dict(model=name, shift=shift, n=n, metric=metric,
                                      method=method, repeats=len(x), mean=x.mean(),
                                      se=x.std(ddof=1)/np.sqrt(len(x))))
    return estimates
