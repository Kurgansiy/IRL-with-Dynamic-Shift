# Inverse reinforcement learning under a change of dynamics

Given one expert trajectory, which compatible reward should we use
to plan after a change in the transition kernel? We study fully observed,
entropy-regularized control with known source and target dynamics. The expert's
reward, temperature and discount stay fixed. The learner observes neither
rewards nor target demonstrations.

[Preprint PDF](paper/main.pdf) · [LaTeX source](paper/main.tex) · [Experiment guide](code/README.md) · [Reference results](code/reference/) · [Extended benchmarks and launch commands](code/BENCHMARKS.md)

Run the extended CPU and neural suite from `code/` with `python launch.py --profile smoke --offline` after installing `requirements-control.txt`. For a CPU-only setup, install `requirements-bench.txt` and add `--stage cpu`. Preview larger runs with `python launch.py --profile full --dry-run`.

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

For small shifts with a simple positive top eigenvalue,
[Section 4.5](paper/newton.tex) gives a second solver. Starting from LS,
[Newton's method](code/shift/newton.py) optimizes the two worst directions
and their weight using three soft plans per step. The limit is a globally
minimax reward for that target. The first three excess bounds are
$O(h^3), O(h^5), O(h^9)$. All three powers are sharp in routing. With the
gap throughout the expert class and exact derivatives, $O(\log\log(N+3))$
steps suffice for either target-dependent rate below. See the
[proofs and precision requirements](paper/newton_proofs.tex) and the
[worked example](code/README.md#newtons-method-for-small-shifts).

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

The shift and expert are fixed before sampling. We measure excess above
the population minimax value for this expert and target. The two columns
differ in when nature chooses a compatible true reward.

* [Fixed reward](paper/fixed.tex) uses the largest **expected** regret over
  compatible rewards. Nature chooses before the trajectory and the learner's
  private randomization.
* [Adaptive reward](paper/minimax.tex) uses the **expected largest** regret.
  The worst reward can depend on the realized policy.

For one trajectory of $N$ consecutive expert state-action pairs and
$|\delta|\le h$ with $h$ small, Theorems 4.5 and 4.7 give the following
matching rates up to constants, including randomized rules.

| Rule | Fixed reward | Adaptive reward |
| --- | --- | --- |
| BC, one policy for every target | $N^{-1}+h^2$ | $N^{-1}+h^2$ |
| IRL, one reward with replanning | $N^{-1}+h^3$ | $N^{-1}+h/\sqrt N+h^3$ |
| Target, a decision using the data and target | $N^{-1}$ | $N^{-1}+h/\sqrt N$ |

The comparison assumes the finite tabular experiment A8 and the respective
nondegeneracy conditions for the BC and IRL lower bounds. For the fixed-reward
Target upper bound we require a simple positive top eigenvalue throughout
the compact expert class. The adaptive rates also hold for fixed quantiles
above 75%.

Fitted LS matches Target and improves in order on BC for
$N^{-1/2}\ll h\ll N^{-1/3}$ with fixed rewards. For adaptive rewards the
upper threshold is $N^{-1/4}$. Under the additional hypotheses of Corollary 4.6
and $B_*>0$, the LS risk divided by the optimal unrestricted IRL risk tends
to four when $h$ tends to zero above the respective threshold.

* [Appendix B.4](paper/exact_pair.tex) proves the local characterization
  by two least favorable rewards. The [rank-two numerical test](code/tests/test_pair.py)
  checks the pair equations and the two worst directions on a grid.
* [Appendix B.5](paper/rate_lower.tex) derives the statistical lower
  bounds using nearby expert policies with overlapping trajectory laws.
* [Appendices B.6 and B.7](paper/rate_upper.tex) prove the matching upper
  bounds, the quantile results and the sharper constants, and check the
  assumptions in a neighborhood of the routing expert.
* [Appendix B.8](paper/fixed_random.tex) uses four predetermined pairs of
  shifts and true rewards. Even an arbitrary distribution of the learned
  reward cannot reduce the cubic coefficients. For draws in the population
  compatible budget, their mean weakly improves each fixed test for small
  shifts.
* [Appendix B.9](paper/fixed_stat.tex) controls the bias of the fitted
  policy table to order $N^{-1}$. A uniform Taylor bound for each fixed
  true reward eliminates the $h/\sqrt N$ term.

## Estimation from one Markov trajectory

[Sections 4.1 and 4.2](paper/statistics.tex) bound the additional worst-case regret
when the expert policy is estimated. [Appendices B.1–B.3](paper/statistical_proofs.tex)
give the proofs. The bounds use the same population reward set for all fits.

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

## Online rewards and local asymptotics

[Section 5](paper/online.tex) fits a single LS reward while processing the
expert actions in order. The fast iterate estimates conditional action
probabilities. The slow iterates estimate the log policy reward and its
shaping potential. Averaging the slow iterates gives root-$N$ accuracy and
bias $O(N^{-a})$ for fast and slow step exponents $1/2<a<b<1$. Under A8
and the rate theorem's lower bound conditions, $a\ge 2/3$ suffices to
attain both IRL rates. See the [implementation](code/README.md#online-reward-estimation).

The local constants concern $1/\sqrt N$ neighborhoods of an interior
expert with a simple positive leading eigenvalue. The IRL lower bounds
also use the condition on invisible directions in Eq. (27).

* At $h=cN^{-1/3}$ with fixed truth, multiply excess by $N$. The statistical
  cost is $V$ for both Target and IRL. A common reward adds
  $c^3|\beta_D|/4$ in the optimum and $c^3|\beta_D|$ with uncorrected LS.
  The exact fixed-truth TTSA limit uses $a>2/3$.
* At $h=cN^{-1/4}$ with adaptive truth, multiply excess by $N^{3/4}$.
  An optimally corrected common reward matches Target exactly in this
  local limit if and only if $c^2|\beta_D|/\sigma\le 1.87812\ldots$.
  Above the threshold there is a strict gap.

Appendix C gives the [TTSA assumptions and moment bounds](paper/online_proofs.tex),
the [limit laws and confidence bound](paper/critical_proofs.tex) and
the [local minimax proofs for all three classes](paper/local_proofs.tex).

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
document. The default Python run produces the transfer figures.
Use `python check_online.py --plot ../paper/critical.pdf` from `code/`
to regenerate the local minimax curve.
