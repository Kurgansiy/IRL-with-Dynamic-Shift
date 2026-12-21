# Exact examples of reward transfer

Only the dynamics change. All policies observe the full state. All methods get the
same source state-action trajectory and the known source and target kernels. No
rewards or target demonstrations enter fitting. The evaluator knows the reward.

For the interactive junction, shaping stress test, dense solver comparisons, statistical regimes, road networks and physical control, see the [extended benchmark guide](BENCHMARKS.md). The [reference bundle](reference/bench/) includes plots and numerical tables.

## Run

From the root of the repository, use Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.txt
cd code
python -m unittest discover -s tests -v
python run.py
```

The default run takes seconds on a CPU. It writes to `code/runs/default/`,
including the two figures as PNG and vector PDF. The checked-in summaries in
[reference](reference/) use Python 3.12, NumPy 2.3.5 and Matplotlib 3.10.8.
The per-replicate CSV is regenerated locally. Figures require Matplotlib.
All commands below assume that the working directory is `code/`.

The test suite includes a three-state example for Theorem 4.4 with two
independent directions of reward ambiguity. It solves the stationarity
and equal-loss equations for the two rewards, then checks the result
against 4,096 directions for shifts of both signs. Run the following command for this check alone.

```bash
python -m unittest discover -s tests -p test_pair.py -v
```

```bash
# Fast check with no graphics
python run.py --no-plots --repeats 4 --sizes 512 2048 --out runs/smoke

# Change the target used for the learning curves and reward slice
python run.py --model routing --shift -0.4 --out runs/reverse

# Continuous state with finite actions
python run.py --model compact --sizes 512 4096 32768 --repeats 100 --out runs/compact

# Continuous state and action, wider quadratic uncertainty set
python run.py --model gaussian --gaussian-budget 0.78 --out runs/gaussian

# Refresh the figures embedded in the preprint after the default run
cp runs/default/transfer.pdf runs/default/diagnostics.pdf ../paper/
```

`python run.py --help` lists all options. Each model has a distinct seed derived
from `--seed`. Selecting one model gives the same draws as its run within `all`.
The run stops if a proposed Gaussian setting has no stabilizing solution.
Use a separate output directory for each configuration.

## Minimax reward for a known target

The finite-state solver in [shift/minimax.py](shift/minimax.py) implements
Algorithm 1. Here is a population check on the routing model. Run from
`code/` after installing the requirements.

```bash
python - <<'PY'
from shift.minimax import minimax_reward
from shift.tabular import Routing

env = Routing()
shift = 0.4
expert = env.optimum(env.truth(), 0.)
fit = minimax_reward(env.kernel(), env.kernel(shift), expert,
                     env.stationary(expert), [1., 0., 0.],
                     gamma=env.gamma, temp=env.temp, budget=env.budget, steps=512)
policy = env.optimum(fit.reward, shift)
ends = env.endpoints(expert)
def worst(pi):
    return max(env.regret(pi, env.optimum(r, shift), shift) for r in ends)
print("effective rank, grid size:", fit.rank, fit.directions)
print("best step, certificate:", fit.best_step, fit.certificate)
print("actual excess:", worst(policy) - worst(env.minimax(ends, shift)))
PY
```

Expect rank 1, two endpoints and both excess and certificate near
$2.14\times10^{-7}$. The exact minimax solution is only used to check the
result. For demonstrations, replace `expert` with the positive fitted policy
and recompute its stationary law. The certificate then applies to the
**fitted** uncertainty set. The function signals an empty budget with
`ValueError`. For the statistical rule in Theorem 4.5 use the fitted LS reward
alone in that case.

`fit.reward` is the compatible reward with the smallest certificate.
`fit.last_reward` is the reward after the last update. `fit.lower` and
`fit.certificates` record the dual lower bounds and bounds on the excess
of the exact target planner at each pre-update reward. The solver accounts
for Bellman residuals and grid error. As with the analytic benchmarks,
floating-point roundoff and the numerical rank decision are outside the
mathematical guarantee. The grid is intended for low effective ranks.
`max_directions` limits its size before deduplication to 100,000 by default.

```bash
python -m unittest discover -s tests -p test_minimax.py -v
```

## Newton's method for small shifts

[shift/newton.py](shift/newton.py) implements Theorem 4.9 for
$Q=P+\delta D$. It optimizes the two unit directions and the weight
jointly, starting at the leading eigenvector, its negative and equal
weights. Each iterate uses three soft plans. Both the gradient and the
Hessian are analytic. The solver evaluates normalized regret and occupancy
differences with scaled Bellman updates to avoid subtracting close returns.

```bash
python - <<'PY'
import numpy as np
from shift.newton import newton_reward
from shift.tabular import Routing

env = Routing()
P = env.kernel()
D = (env.kernel(.5) - P) / .5
expert = env.optimum(env.truth(), 0.)
delta = .1
fit = newton_reward(P, D, delta, expert, env.stationary(expert),
                    [1., 0., 0.], gamma=env.gamma, temp=env.temp,
                    budget=env.budget, steps=4)
exact = env.minimax(env.endpoints(expert), delta)
print("normalized gradient norms", fit.residuals)
print("dual lower bound", fit.dual)
print("maximum policy error", np.abs(fit.policy - exact).max())
np.testing.assert_allclose(fit.policy, exact, atol=1.e-12, rtol=0.)
np.testing.assert_allclose(env.optimum(fit.reward, delta), exact, atol=1.e-12, rtol=0.)
PY
```

The returned `reward` is a source-compatible mixture of `endpoints`, with
`weight` on the first entry. Replan with this reward under the target.
The solver also returns that `policy` and the current dual value `dual`
up to numerical errors. The dual value is a lower bound on the true
minimax value for the supplied expert in exact arithmetic.

* `steps` limits Newton updates. With zero updates the result is LS.
  The algorithm stops earlier if the normalized gradient norm is at most
  `tolerance`. Check `residuals[-1]` when using a small iteration limit.
  `bellman_tol` is a residual tolerance for the value divided by the shift.
* The proof requires a simple positive leading eigenvalue and a sufficiently
  small shift. The code checks the numerical gap, chart feasibility and
  local concavity. Passing those checks does not certify global optimality
  for a large shift. Use the grid algorithm above for a global certificate.
* With data, supply the positive fitted policy and its stationary source
  law. Corollary 4.10 uses LS as a fallback if the fitted problem is
  undefined. Roundoff and numerical rank decisions are outside the theorem.

To check sharpness, the first command below evaluates the routing
iterations with 90-digit decimal arithmetic after computing the source
geometry. It reports excess divided by $h^3,h^5,h^9$ at steps 0, 1 and 2.
The tests also check a rank-two example against an independent solution,
guard against a repeated leading eigenvalue and compare fixed and
adaptive true rewards for a randomized learner.

```bash
python check_newton.py
python -m unittest discover -s tests -p test_newton.py -v
python -m unittest discover -s tests -p test_pair.py -v
```

## Online reward estimation

[Section 5](../paper/online.tex) learns a reward from one trajectory under
the known source kernel. The example simulates a trajectory for reproducibility.
`online_ls` itself accepts a one-pass iterator of integer state-action pairs.
Run the commands from `code/`.

```bash
python - <<'PY'
import numpy as np
from shift.online import online_ls
from shift.tabular import Routing

env = Routing()
expert = env.optimum(env.truth(), 0.)
stream = iter(env.sample(expert, 8192, np.random.default_rng(42)))
fit = online_ls(env.kernel(), stream, gamma=env.gamma, temp=env.temp, floor=.01)
print(fit.count, env.optimum(fit.reward, .1)[0, 1])
PY
```

The output shows the number of observations and the probability of action 1
at state 0 after replanning at shift 0.1. The reward uses the averaged slow
iterates. Each update costs $O(|S|+|A|)$ with $O(|S||A|)$ working memory
beyond the source kernel. Training solves no linear system. Use a positive
`floor` below the smallest expert probability to keep the smoothed logarithm
exact at the population solution.

The default amplitudes and offset illustrate finite steps. The proof assumes
a sufficiently small slow-to-fast amplitude ratio and a sufficiently large
offset $\lceil Kp^{1/a}\rceil$ at moment order $p$. For the quantitative
coverage bound only, set $p=\lceil\log N\rceil$, $a=3/4$ and
$b=3/4+\log\log N/\log N$ for sufficiently large $N$. This inference step
also needs the half-count table and fitted model derivatives.

```bash
python check_online.py --plot runs/critical.pdf
python -m unittest discover -s tests -p test_online.py -v
```

The first command reports $V,\sigma,\beta_D$ for routing, evaluates the
equality threshold and plots the **limiting** adaptive risk from Section 5.
To refresh the preprint, use `--plot ../paper/critical.pdf`. The function
`adaptive_constant(r)` in [online.py](shift/online.py) takes
$r=c^2|\beta_D|/\sigma$ and returns $|d_*|/\sigma$ and the optimized IRL
risk divided by $c\sigma$. The tests compare the recursion with explicitly
averaged iterates, the scalar constants with full matrix calculations, and
the one-dimensional optimum with a grid search.

## Reading the comparison

The score is normalized soft regret
$\Delta_\delta(\pi,R)=J^*_\delta(R)-J_\delta(\pi,R)$, where
$J=(1-\gamma)\mathbb E\sum_{t\ge0}\gamma^t(R_t+\lambda H_t)$.
Here $\gamma=0.9$ and $\lambda=1$. Smaller values are better.
The Gaussian example uses differential entropy. Scores are analytic to
floating-point precision. There are no Monte Carlo target rollouts.

1. **LS** minimizes the squared reward norm under the stationary source
   state-action law among rewards compatible with the fitted expert.
2. **Log / BC** plans with $\lambda\log\widehat\pi_E$. Its optimal policy is
   the fitted expert for every target kernel because the soft value is zero.
3. **Anchor** fixes the reward of a reference action to zero at every state.
   The actions are `−`, `(−,−)` and `0` in the three examples below.
   This is a baseline for a choice of normalization. It may fall outside the ball.
4. **Minimax** uses the population expert and a known ambiguity budget. It
   minimizes the maximum regret over compatible rewards. It is an oracle
   benchmark. No fitted method sees its inputs or outputs.

To compare the two risks in Theorems 4.5 and 4.7, take rows of
`samples.csv` for a single model, shift, method and trajectory length.
Write `left` and `right` for their two columns of endpoint losses.
For a fixed true reward, compute `max(left.mean(), right.mean())`.
For an adaptive true reward, compute `np.maximum(left, right).mean()`.
Subtract the same population minimax regret in either case. These are
empirical comparisons at one expert and shift. Taking the maximum of
two sample means can still have upward bias at finite replication count.

For `fixed` the evaluator always uses the hand-specified reward in each
model's `truth()`. We choose this reward before computing the expert or LS.
For `worst`, keep the evaluation set fixed at the **population** expert,
including when scoring noisy estimates. All rewards in it explain the same
source data. At the default budgets, both the fixed and log rewards belong to
the set up to additive constants. Changing the budgets changes the set and
may exclude those rewards. They remain useful pointwise controls.

| File | Contents |
|---|---|
| [config.json](reference/config.json) | Constants, seeds, trajectory lengths and shift |
| [population.csv](reference/population.csv) | Exact source policy, shifts from −0.5 to 0.5 plus local points. `left` and `right` score the two boundary rewards, `worst` takes their maximum and `excess` subtracts the minimax value |
| [compatible.csv](reference/compatible.csv) | Pointwise regret at $(1-t)R_-+tR_+$ for 101 values of `weight` $t$. This grid is used only to draw the curve |
| `samples.csv` | One row per model, sample size, replicate and fitted method |
| [summary.csv](reference/summary.csv) | Means and standard errors across independent trajectories, including the paired difference `log_minus_ls`. A positive difference favors LS |

The `log_control` column uses a second possible ground truth,
$\lambda\log\pi_E$ with the **population** expert. Here population BC is
exactly optimal. It is a check against interpreting a worst-case advantage
as a pointwise guarantee. Both curves can also be compared at the right
endpoint of the reward slice, where BC beats LS in all three default examples.

![Fixed rewards, worst cases and sampling error](reference/transfer.png)

The first two columns use the exact expert. The third uses the fixed reward
and reports means with one standard error on log axes. The default uses
64 independent runs. Within each run the methods share the same trajectory
and the five lengths are nested prefixes. All values in this figure are
multiplied by 1,000. The CSV files store unscaled scores.

![Reward slices and local behavior](reference/diagnostics.png)

The left column varies the ground truth while holding the demonstration
law fixed. The right column examines the predicted quadratic scaling.
LS and minimax nearly coincide near zero. The gap is easier to see in the
Gaussian model at larger shifts.

## Why each computation is exact

Write $B_Pf=f-\gamma Pf$. All three models recover three compatible
representatives and then reoptimize in the target. For a fixed policy,
regret is convex in the reward. In each benchmark the effective uncertainty
reduces to an interval, so the maximum is attained at an endpoint.
An optimizer for an endpoint mixture that equalizes the two losses is
minimax. Its common loss lower bounds the worst loss of every policy by
averaging the endpoint losses with the same weights. The two binary
decisions use a closed-form log-partition secant. The Gaussian model uses
a one-dimensional bisection to machine precision.

### Routing — three states, two actions

At the hub, action $u\in\{-1,1\}$ goes right with probability
$(1+qu)/2$. The source has $q=-0.25$ and the target adds $\delta$ to $q$.
Each outlet returns to the hub with probability 0.65 and otherwise stays.
Only the right outlet charges costs, 3 and 0.4 for the two actions.
Deployment starts at the hub. The difference in outlet soft values is a
log-sum-exp difference divided by $1-\gamma(1-0.65)$. This determines
the hub policy and every occupancy analytically. The source fit uses a
half-count per cell and recomputes the stationary law from those estimates.

The run also prints the predicted leading constant for the minimax regret
from the differentiated source Bellman equation. The test suite checks
it against the exact minimax values at shifts of both signs, divided by
the squared shift.

The entire compatible norm ball has budget $M=0.50$. Transfer depends
only on the right-minus-left potential. Its extrema are obtained by solving
one linear system with $B_P^\top\operatorname{diag}(\rho_E)B_P$.

Run `python check_cubic.py` to reproduce the routing calculation in Appendix A.10.
The script evaluates the exact minimax secant and both endpoint KL losses
using 50-digit decimal arithmetic after fitting the source geometry. The
three columns compare the LS cubic excess, the fourth-order bound after
correction, and one unrestricted reward evaluated at four shifts. The
last column is a maximum over just those four points.

### Compact — continuous state, four actions

The state and initial law are on $[-1,1]$, with uniform initial law. An action
$(u,v)\in\{-1,1\}^2$ steers and serves. The source resets uniformly and
the target next-state density relative to the uniform law is $1+\delta u y$.
The fixed utility is $\log p_u(u)+\log p_v(v|x)-0.4x$, with
$p_u(+)=0.6$ and $p_v(+|x)=0.75+0.18x$. The fit uses a smoothed steering
frequency and affine least squares on the service indicators, clipping
both endpoint probabilities to $[0.02,0.98]$.

All state-only offsets $g$ are compatible here. LS centers log probabilities
conditionally on the state. For any $g$ added to the log reward, steering
log odds change by $2\gamma\delta\,\mathbb E[Xg(X)]/\lambda$. The service
policy stays fixed. Thus the full $L^2$ ambiguity ball with residual radius
$b=0.30$ has extremizers $R_{\rm LS}\pm b\sqrt{3}x$. For steering
probability $p$, discounted state occupancy has density
$1+\gamma\delta(2p-1)x$ relative to uniform. Integrating log-affine
terms against degree-two polynomials gives the exact scores.
`log_moments` uses a convergent expansion near a removable singularity.

### Gaussian — real state and action

The dynamics are $X'=0.72 X+(1+\delta)A+0.35 Z$ with independent standard
Gaussian noise. The initial law is standard normal and
$R=-(X^2+A^2)/2$. The source fit uses conditional Gaussian maximum likelihood.
The target soft Riccati equation is a scalar quadratic. We select the root
with integrable action density and finite discounted second moment.
All values and KL losses use analytic Gaussian moments.

Here the ambiguity set is **restricted to even quadratic rewards** in
$(X,A)$ with budget $M=0.75$. It does not represent a worst case over
arbitrary functions on the real line. After removing the constant, its
single shaping direction is $B_P(x^2/\tau^2-1)$, where $\tau^2$ is the
stationary source state variance. The source norm and projection are
computed by Gaussian moment identities. See the preprint for the coefficients.
