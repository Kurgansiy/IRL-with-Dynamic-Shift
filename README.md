# Inverse reinforcement learning under a change of dynamics

Given one expert trajectory, which compatible reward should we use
to plan after a change in the transition kernel? We study fully observed,
entropy-regularized control with known source and target dynamics. The expert's
reward, temperature and discount stay fixed. The learner observes neither
rewards nor target demonstrations.

[Preprint PDF](paper/main.pdf) · [LaTeX source](paper/main.tex) · [Experiment guide](code/README.md) · [Reference results](code/reference/)

## Why estimate a reward?

Behavioral cloning (BC) keeps the expert policy. Planning with the fitted log
policy reward does exactly the same under **any** new dynamics. The
least-squares (LS) choice minimizes the stationary mean squared reward
among all compatible rewards. Replanning with it can change the policy.

For finite state and action spaces, LS and the minimax oracle have the same
leading quadratic regret as the dynamics change. The worst-case excess of
LS is at most cubic in the shift. The paper gives a spectral formula for
the coefficient, a relative guarantee for arbitrary target kernels and
conditions for strict improvement over BC. With a strictly positive source
kernel and at least two actions, LS is the unique fixed compatible reward
up to constants that is locally minimax to second order in every direction.

See the [statements](paper/theory.tex) and [proofs](paper/proofs.tex).

## Exact reward for a known target

For an arbitrary target kernel $Q$, the minimax policy is obtained by
planning with a **compatible** reward. This reward is the mean of a law
maximizing the Jensen gap of the optimal soft return. One such law uses
at most $1+r_Q$ worst rewards. Here $r_Q\le\operatorname{rank}(Q-P)$
counts the effective directions after removing target shaping on reachable
states. The reward is unique in the reduced coordinates.

* [Sections 2.3 and 2.4](paper/dual.tex) give the duality, rank reduction,
  Algorithm 1 and its guarantees. The [duality proof](paper/dual_proofs.tex)
  handles compact convex reward sets and does not require a small shift.
* The [convergence proof](paper/fw_proofs.tex) gives a computable upper bound
  on excess over the population minimax value. Returning the best certificate
  among $T$ steps gives $O(1/T)$ excess. The last compatible reward converges
  in the stationary norm and its excess is bounded by $O(1/\sqrt T)$.
* The [finite oracle](code/shift/minimax.py) uses two endpoints at rank one.
  For larger ranks a single grid is reused across steps. Its size grows
  exponentially with effective rank. See the [example](code/README.md#minimax-reward-for-a-known-target)
  and [independent checks](code/tests/test_minimax.py).

On a fitted expert, the grid algorithm adds $O(h^2/(T+1))$ to the expected
excess bound in Theorem 4.5. Taking $T=\max\{1,\lceil h\sqrt N\rceil\}$
suffices to preserve the target-dependent statistical rate.

## The cost of choosing one reward before the shift

[Sections 3.4 and 3.5](paper/cubic.tex) give the results for a positive
residual radius and a simple, positive leading eigenvalue.

* **Theorems 3.7 and 3.8.** The excess of LS over the population minimax
  value is $|\beta_D|\,|\delta|^3+O(\delta^4)$. A source-compatible
  correction for a known shift reduces the excess to $O(\delta^4)$.
  The correction uses the budget and the third derivative of the optimal
  return. See the [expansion and proof](paper/cubic_proofs.tex).
* **Theorem 3.9.** Choose one reward to use at all shifts in $[-h,h]$ and let
  the planner use the realized dynamics. Under the stated coverage and
  linear-algebraic condition, the best worst-case excess has cubic
  coefficient $|\beta_D|$ for source-compatible rewards and
  $|\beta_D|/4$ for unrestricted rewards. This allows the reward to depend
  on the radius. The [proof](paper/universal_proofs.tex) also covers random
  choices and derives the unrestricted constant for one-sided shifts.
* **Corollary 3.11.** The [examples](paper/cubic_examples.tex) verify the
  lower bound in routing and show why the extra condition matters.
  Run `cd code && python check_cubic.py` from the repository root to
  reproduce the numerical check.

## Minimax rates from one trajectory

[Section 4.3](paper/minimax.tex) compares the information available to
three decision rules. The loss is the worst compatible regret of the
realized policy minus the population minimax value. The maximum over
compatible rewards is **inside** the expectation over demonstrations.
The shift is fixed before sampling.

For a fixed finite model under Assumption A8 and the nondegeneracy
conditions in Theorem 4.5, the following are matching rates for small
shift radii $h$ and $N$ consecutive expert state-action pairs.

| Rule | Minimax expected excess |
| --- | --- |
| A single policy for all targets | $N^{-1}+h^2$ |
| One reward, replanned under each target kernel | $N^{-1}+h/\sqrt N+h^3$ |
| A policy chosen using both the data and the target | $N^{-1}+h/\sqrt N$ |

For $N^{-1/2}\ll h\ll N^{-1/4}$ the fitted LS reward matches the last
rate and improves on reusing one policy. The comparison allows arbitrary
randomized rules. The same rates hold for fixed quantiles above 75%.
Under the additional hypotheses of Corollary 4.6, the large-shift
asymptotic within the local model ($h\to0$, $N^{1/4}h\to\infty$) gives
a factor of four between the LS risk and the best unrestricted
single-reward risk.

* [Appendix B.4](paper/exact_pair.tex) proves the local characterization
  by two least favorable rewards. The [rank-two numerical test](code/tests/test_pair.py)
  checks the pair equations and the two worst directions on a grid.
* [Appendix B.5](paper/rate_lower.tex) derives the statistical lower
  bounds using nearby expert policies with overlapping trajectory laws.
* [Appendices B.6 and B.7](paper/rate_upper.tex) prove the matching upper
  bounds, the quantile results and the sharper constants, and check the
  assumptions in a neighborhood of the routing expert.

## Estimation from one Markov trajectory

[Sections 4.1 and 4.2](paper/statistics.tex) bounds the additional worst-case regret
when the expert policy is estimated. [Appendices B.1–B.3](paper/statistical_proofs.tex)
gives the proofs. The bounds use the same population reward set for all fits.

* **Theorem 4.1** gives a deterministic transfer bound for any estimated
  reward. At a shift $\delta$ and stationary reward error $\varepsilon_N$,
  the excess over the population minimax value is at most a constant times
  $|\delta|^3+|\delta|\varepsilon_N+\varepsilon_N^2$.
* **Theorem 4.2** combines [Belomestny et al., Theorem 4.5](https://arxiv.org/pdf/2512.06956v2)
  with a perturbation bound for the fitted stationary law. With high
  probability the result holds for every target kernel on the same event.
* **Corollary 4.3** specializes the rate to tabular policies, including
  the half-count fit in routing under the stated interior condition.
  For a fixed finite model with positive leading constant, LS attains
  the population minimax ratio almost surely along one trajectory when
  $\delta_N\to0$ and $N\delta_N^2/\log N\to\infty$.

The continuous examples illustrate behavior beyond the finite-state theorems.

## Results at a shift of +0.4

The entries below are normalized target regret multiplied by 1,000.
Smaller values are better. This table assumes the source expert is known
exactly. The last column is the optimal worst-case loss with a known budget.

| Model | Fixed LS | Fixed BC | Worst LS | Worst BC | Minimax |
|---|---:|---:|---:|---:|---:|
| Three states, two actions | 4.389 | 15.414 | 11.073 | 26.621 | 11.004 |
| Continuous state, four actions | 0.260 | 1.113 | 1.896 | 3.691 | 1.883 |
| Gaussian state and action | 5.539 | 38.864 | 16.974 | 55.611 | 14.647 |

The fixed rewards are specified before solving for the expert. The worst
case ranges over the full compatible stationary norm ball in the first two
models and over compatible even quadratics in the Gaussian model. All three
target problems are solved analytically to floating-point precision.

![Population regret by shift and estimated-policy regret by trajectory length](code/reference/transfer.png)

The right column uses **one trajectory per fit**, with 64 independent
replications and paired comparisons. Short trajectories can erase or reverse
the gain. BC also wins on some compatible rewards even with perfect knowledge
of the expert. The [reward sweep](code/reference/diagnostics.png) holds the
demonstration law fixed and changes the evaluation reward.

## Reproduce

From the repository root with Python 3.10 or newer, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.txt
cd code
python -m unittest discover -s tests -v
python run.py
```

Outputs go to `code/runs/default/`. See the [experiment guide](code/README.md)
for individual models, CLI options, settings, analytic formulas and CSV fields.

## Build the draft

The `paper/` directory is self-contained. It includes the style and
bibliography files from the [ICML 2027 template](https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip)
and uses its `preprint` option. The author list is a placeholder.
With a TeX distribution, BibTeX and latexmk installed, run from the root

```bash
cd paper
latexmk -pdf -halt-on-error main.tex
```

For Overleaf, upload the contents of `paper/` and set `main.tex` as the main
document. The included vector figures come from the default Python run.
