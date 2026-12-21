# Experiments on reward transfer under a change of dynamics

Can a single reward extracted from source demonstrations support good decisions after the transition kernel changes? The suite measures three different outcomes. These are regret under a specific hidden reward, worst-case regret over compatible rewards, and the excess above the best target-aware decision. A lower worst-case loss does **not** imply better performance on every individual reward. In the physics experiments, the comparison is in returns and **higher is better**.

## Quick start

Use Python 3.11 or 3.12. The commands below start at the repository root on Linux. For a CPU-only installation of PyTorch, the optional first pip line avoids downloading a CUDA runtime. For GPU runs use a PyTorch build appropriate for your machine.

```bash
python -m venv .venv
source .venv/bin/activate
cd code
# Optional on CPU
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-control.txt
python -m unittest discover -s tests -v
python -m unittest discover -s suite_tests -v
python launch.py --profile smoke --offline
```

The **CPU experiments alone** only need `python -m pip install -r requirements-bench.txt`. Use `--stage cpu` on the launcher. The three physics tests skip when those dependencies are missing. No GPU, display, paid service or dataset is needed for the offline smoke run. The first use of Numba includes compilation.

### Recommended order

```bash
# Inspect the expensive stages without starting a job
python launch.py --profile full --dry-run

# Fetch once on a machine with access to raw.githubusercontent.com
python bench.py --profile full --download

# Check the medium-sized CPU protocol, then run the paper-scale CPU suite
python launch.py --profile pilot --stage cpu --workers 4 --offline
python launch.py --profile full --stage cpu --workers 8 --offline

# Time one physics comparison before committing to the large training budget
python launch.py --profile pilot --stage control --worlds pointmaze --methods log airl --devices cpu

# All physics experiments, two independent workers on two CUDA devices
python launch.py --profile full --stage control --devices cuda:0 cuda:1
```

To run everything in sequence with one command, use the following from `code/`.

```bash
python launch.py --profile full --workers 8 --devices cpu cpu cpu cpu
```

The default device is CPU. One entry in `--devices` starts one worker. Repeating a device schedules multiple independent processes on that device. `--workers` controls the CPU suite separately. Small SAC networks often benefit from parallel independent CPU jobs. Benchmark the actual hardware first. Do not use `--frames` for the large run unless the renderer and storage have been checked.

| Profile | CPU study | Neural study in the launcher |
| --- | --- | --- |
| `smoke` | Tiny grids, two routing models, offline toy road network | Pendulum, one seed, 100 expert and 64 replanning steps, two evaluation episodes |
| `pilot` | Six routing models, two public networks, 60 sampled roads per city | PointMaze and HalfCheetah, one seed, 40k expert and 20k replanning steps, eight episodes |
| `full` | 54 routing models, five networks, 24 dense solver problems | All six systems, five seeds 2027–2031, 1M expert and 300k replanning steps, 30 episodes |

The default full neural study has **30 independent world/seed jobs**, 1,995 SAC replans and **646,950,000 SAC training steps** including expert and imitation training. Demonstrations and evaluation are additional. Smoke results only check the pipeline. The pilot has one seed by default and cannot estimate variability across runs. The full study can take days or longer. The launcher reports the planned cost before reusing completed jobs. Subset it with `--worlds`, `--methods`, `--seeds` and `--no-scale-control`. For example, the following studies the log-policy reward without the other five reward estimators.

```bash
python launch.py --profile full --stage control --worlds pointmaze halfcheetah ant \
    --methods log --seeds 2027 2028 2029 --devices cpu cpu cpu --dry-run
```

## Where to look

By default `launch.py` writes to `runs/all/PROFILE/`. All experiment outputs are ignored by Git. The original three analytically solvable comparisons and the cubic, Newton and critical-constant checks run alongside the new studies. See [the exact experiment guide](README.md) for their definitions.

| Path under the run | What to examine |
| --- | --- |
| `exact/` and `logs/{exact,cubic,newton,online}.log` | Tabular, compact continuous and Gaussian models, numerical order checks |
| `bench/twins/junction.html` | Move the offline slider to swap two roads. Inspect `twins.pdf` and `sweep.pdf` |
| `bench/shaping/attack.csv` and `shaping.pdf` | Whether canonicalization removes sensitivity to arbitrary source shaping |
| `bench/solvers/solvers.csv` and `iterations.csv` | Global certificates, independent angular evaluation, dual bounds and Newton failures |
| `bench/phase/collapse.pdf`, `regimes.pdf`, `active.pdf` | Rescaled risks, crossover regions and the shift selected on held-out paths |
| `bench/coverage/inference.pdf` and `coverage.csv` | Coverage, distribution error and estimation accuracy for paired estimators |
| `bench/roads/CITY/` | `summary.csv`, `ranking.csv`, `groups.csv`, `prediction.pdf` and maps where coordinates exist |
| `control/summary.csv`, `scale_summary.csv` and `control.pdf` | Paired mean transfer gains and standard errors across seeds |
| `control/by_seed.csv`, `pairs.csv`, `target_pairs.csv`, `episodes.csv` | Check direct BC, source expert, task-trained SAC, source consistency and individual shifts |

Figures have both PNG and PDF versions. The benchmark and control manifests store seeds, configuration, a digest of Python sources and installed library versions. Detailed inputs include the simulated kernels, policies and state-action counts, individual scaled losses, graph arrays and training checkpoints. The launcher records the actual commands and output under `logs/`.

### Resuming and splitting runs

* **Repeat the same command** to resume. A unit receives `complete.json` only after it finishes. The CPU jobs are separate by suite, routing model, coverage horizon and city. Cached road computations are further split into blocks of ten individual roads and one group at a time. Neural runs resume at expert, fitted reward and each target/method/variant boundary. A stopped SAC call restarts that unit from its seed.
* `--out PATH` selects a different root. Use a fresh path after modifying code or training sizes. Keep the same path to add seeds, environments, methods or the scale comparison with unchanged settings. Do not run two copies of the same job concurrently. The reports summarize all completed jobs in the chosen root. A failed subprocess leaves a nonzero exit status and the other independent jobs can finish.
* For cluster arrays, submit disjoint world/seed pairs with `control.py --no-report` to a shared directory. Run the aggregation once after all jobs finish. Use the same profile and frame setting for all tasks. The summary requires the source and every shift for each raw/LS pair. Inspect the number of seeds before comparing rows. If a task fails the log records the variant. Keep failures in the analysis.

```bash
python control.py --profile full --worlds ant --seeds 2027 --device cuda:0 \
    --scale-control --no-report --out runs/cluster
python control.py --report-only --out runs/cluster

# Standalone CPU jobs use a different default output root, runs/bench/PROFILE-SEED
python bench.py --profile full --only twins shaping solvers phase coverage --workers 8
python bench.py --profile full --only roads --offline --workers 5
python bench.py --profile full --report-only
```

The standalone CPU command also accepts `--models`, `--repeats`, `--coverage-reps`, `--cities`, `--trials`, `--visits` and `--groups`. Repeat any numerical overrides for the same output root. The standalone neural defaults are one seed, Pendulum and the raw/LS pair. The launcher enables the scale control by default. Use `python bench.py --help` and `python control.py --help` for the remaining switches.

## What the CPU studies measure

The common source representation is $r_f=\lambda\log\pi+B_P f$ with $B_P f(s,a)=f(s)-\gamma P f(s,a)$. The LS representative minimizes the stationary weighted mean square over $f$. The statistical rules estimate policy probabilities from a single source path using half-count smoothing and recompute the stationary distribution using the known source kernel. Target decisions use the new kernel. All tabular gains should be interpreted in light of the ambiguity class used for evaluation.

### Identical demonstrations and different intentions

[twins.py](suite/twins.py) constructs a preference for one action and a preference for its destination. The two optimal source policies agree in every state. The probability of turning left is 90% for each. After a full swap it is 90% for one and 10% for the other. Compare BC, an anchor reward, LS, the center for the two specified rewards and the center over the whole norm ball of radius 1.55. Loss here is per visit to the junction. The sweep also varies the hidden convex combination of the two rewards. This example makes the price of ambiguity visible, including the case in which BC is optimal for the realized reward.

### Sensitivity to potential shaping

[shaping.py](suite/shaping.py) adds 1,000 random potentials of equal source shaping norm to a fixed hidden reward in a dense 12-state, four-action MDP. A change in a single row maps the shaping ambiguity to an interval in one effective coordinate. The code includes the two extreme potentials, so the attack on transfer to the prescribed reward is exhaustive in that coordinate. Compare raw and LS-projected inputs before and after the shift. The code checks agreement of source policies, projection invariance and the endpoint bound. The attack ball is centered on the prescribed input reward. The minimax studies instead intersect the compatible class with an origin-centered norm ball.

### Global and local minimax planning

[solvers.py](suite/solvers.py) uses 24 random dense three-state, four-action MDPs and nine sizes of a rank-two shift. Compare BC, LS, the best certified Frank–Wolfe iterate (512 steps) and one, two or up to five Newton updates. For independent evaluation, whiten the potential ball using Cholesky factors and evaluate 16,384 equally spaced directions in its two-dimensional image. The optimization grid is separate. Newton rejection, including loss of concavity, stays in the table. A small gradient alone is insufficient for global optimality.

The method columns give the largest regret seen on the angular grid. For a fixed candidate, the gradient with respect to a unit-ball coordinate is $Y^\top(d_{\rm opt}-d_{\rm cand})$, of norm at most $2s$ with $s=\max_i\|Y_{i,:}\|_2$. Convexity and the radial gradient at a spherical maximizer bound the angular miss by $s(\pi/L)^2$ for $L$ directions. The `upper` column adds this mesh allowance to the best candidate. The `lower` column takes the best available dual value. This independent numerical interval ignores floating-point and planning tolerance errors. The original global solver separately reports `fw_certificate` with its grid and Bellman terms. Times exclude the independent grid evaluation.

### Where one reward pays a price

[phase.py](suite/phase.py) uses 3, 5 and 7 states and 2, 4 and 6 actions, in a regenerative routing family with two action groups at the hub. The perturbation is one-dimensional. One source policy can support different hidden rewards at the two ends of the compatible interval. Write $L_e$ for excess over the known-policy target minimax value at endpoint $e$. For each signed shift the two empirical criteria are

* `fixed` computes $\max_e \operatorname{mean}_{D} L_e(D)$. The hidden reward is fixed before the path is observed.
* `adaptive` computes $\operatorname{mean}_{D}\max_e L_e(D)$. The hidden endpoint may depend on the observed path.

Each takes the maximum over a finite signed shift grid afterwards. Maximizing noisy empirical means can introduce upward bias. These are finite-grid Monte Carlo diagnostics. The `target` column uses the fitted secant solution, with LS fallback for empty fitted ambiguity sets. Other columns use BC, LS, the target-independent $3/4$ correction for a given radius and the tuned adaptive correction. The reference curves use population constants. The learned corrections use fitted constants.

The full design has 2,048 paths per model and length, eight lengths up to $10^7$ and 17 signed shifts per radius. Admissible radii are tested in absolute units, $N h^3|\beta_D|/V$ and $\sqrt{N}h^2|\beta_D|/\sigma$. The same paths are reused across methods and radii at each length. A separate search chooses a coefficient on 61 points with the first half of the paths and evaluates its worst shift on the second half. `risks.csv`, `search.csv`, `active.csv` and each model's `by_shift.csv` retain the details. Dashed exponents in the heatmaps are references with unit prefactors.

[renewal.py](suite/renewal.py) samples the **exact distribution of pair counts** on a stationary length-$N$ path, including the initial residual dwell and an unfinished last cycle. It uses binomial tails for completed cycles and a Dirichlet-multinomial allocation conditional on their number. This acceleration uses the special outlet dynamics. Tests compare to full enumeration on short paths and direct simulation. The online study below simulates transitions in order.

### Gaussian approximation and online estimation

[coverage.py](suite/coverage.py) compares batch LS and two averaged two-timescale estimators on the same ordered paths. The first uses $a=.75$ and $b=.75+\log\log N/\log N$ with amplitudes 4 and 2. The second uses $.72,.78$ with amplitudes 8 and 5. Both start at a uniform policy and zero slow iterates. The log continuation floor is $10^{-4}$. The Numba implementation is regression-tested against [the original streaming estimator](shift/online.py).

The full run uses 512 paths at each of four lengths up to 1,048,576 in each of two models. Check the scaled LS excess at $h=tN^{-1/4}$ for $t=1$ and the simultaneous maximum over $t\in\{.25,.5,.75,1,1.25\}$. The reference statistic is $\max_t |t|\,|t^2\beta_D-\sigma Z|$ with **one shared normal**. The output includes oracle and fitted 90%, 95% and 99% coverages, Monte Carlo standard errors, Kolmogorov distances, bias, reward MSE and projected variance. Fitted empty balls have a vacuous bound and a separate fallback rate. Timings for batch LS exclude counting, and online timings exclude path generation. Inspect finite-horizon bias, especially when the slow exponent is near one. This is a projected diagnostic for this family.

### Public road graphs with simulated expert behavior

[networks.py](suite/networks.py) downloads **topology, free-flow times and available coordinates** from [TransportationNetworks at the pinned revision](https://github.com/bstabler/TransportationNetworks/tree/d1639b4ef218c17928ba573e806ddf8ba5e7ae6d). The input files remain in `runs/transport` with SHA-256 verification. Copy that directory to an offline machine or supply `--cache PATH`. See the upstream dataset credits and terms for each network. The cities are Anaheim, Austin, Barcelona, Berlin-Center and Chicago-Sketch. The experiment uses no real driver trajectories or observed road failures.

[roads.py](suite/roads.py) keeps directed links, including parallel edges, and adds a wait action at sinks. An expert trades off travel time and recurring destinations. The evaluator fixes this reward before sampling the trajectory or choosing disruptions. The kernel has a uniform trip reset probability of 0.15 and an initial conditional delay probability of 0.08. The target increases the conditional probability of staying at the current node for a selected link. Discount is 0.9 and temperature is one. For uniform initial states, removing the common reset gives an equivalent Bellman equation up to an additive constant, with effective discount 0.765. The source stationary law still uses the actual reset.

* A full run draws one stationary trajectory per network, of length 500 times the number of actions. It samples up to 1,250 distinct non-self links and six delay increases per link, up to complete blockage. `population_bc`, `population_ls` and `oracle` use the known expert policy. `bc`, `ls`, `anchor` and `target` use the same fitted policy. `fixed` evaluates the prescribed hidden reward. `worst` maximizes over the full population compatibility ball of radius two. An empty fitted ball collapses the fitted interval to LS.
* A **single delayed link** has a one-dimensional image. Evaluate the two support endpoints and solve for the center by equating their regrets. `certificate` records their absolute difference. `K` uses the source Bellman derivative and the known population geometry. Compare the prediction $K h^2$ against target minimax regret. `ranking.csv` compares the resulting ranking, fitted edge frequency, stationary mass and sampled edge betweenness by Spearman correlation and top-decile recall. `cvar95` averages the worst rounded-up 5% of sampled links. For networks with coordinates, the map draws the sampled directed links over the full graph and caps the color range at the 97th percentile.
* For **multiple delayed links**, 60 groups per city cover independent, regional and high-flow failures. A common candidate set contains 64 random boundary directions, both coordinate support points and the fixed truth. The `sampled_worst` entries are **lower bounds** on the worst-case losses. They do not identify the minimax order of two policies. Edges are zero-based indices into the saved `graph.npz` arrays. The single-link CSV also gives one-based TNTP node IDs.

## Continuous control under a frozen reward

This is a practical stress test with approximate experts, function approximation, episodic data and finite SAC training. These experiments test whether the LS adjustment helps out of sample. They are outside the scope of the exact tabular guarantees. No training result is assumed in advance.

| Environment | Target changes |
| --- | --- |
| PointMaze | Move the connecting gate of the U-maze to the opposite side or the middle |
| HalfCheetah | Reduced gravity, headwind with air density, reduced actuator gear |
| Ant | Disable two actuators, reduce friction |
| Reacher | Reduce actuator gear, increase damping |
| Pendulum | Increase mass, decrease gravity, reduce actuator power |
| Continuous-force CartPole | Increase pole length or pole mass, reduce force |

[worlds.py](suite/worlds.py) defines every intervention. Actions lie in $[-1,1]$. Ant uses a continuing variant without unhealthy termination or contact-force observations. PointMaze uses fixed start and goal cells with jitter. A change in walls can expose a state inside a source obstacle. We use the source simulator's contact response at the reconstructed state as its extension there. MuJoCo warm starts are disabled. A separate test checks source one-step replay in all six systems. To render the first evaluation episode as a GIF, use `--frames` in a fresh output root with a working graphics backend. Headless MuJoCo may require EGL. Numeric rollouts are saved even with rendering disabled.

### Protocol and controls

1. Train a stochastic SAC expert on the source task. Save a single stream of states, actions, next states and terminal indicators across resets. The imitation procedures never receive the numerical task rewards, source expert weights or target demonstrations. Online variants interact with the source simulator with the task reward masked.
2. Fit one base reward, freeze it and minimize the empirical squared value of $r(s,a)+f(s)-\gamma(1-d)f(y_P)$ on the same demonstration. The two-hidden-layer potential uses gradients through both terms. This is an approximate empirical projection. `norm.json` stores the actual RMS values even if the optimization fails to reduce the RMS.
3. Train fresh SAC policies on every target **including the unchanged source**. Use the raw reward, its LS adjustment and, in the launcher, a raw reward rescaled to match the empirical RMS of the LS adjustment. The latter changes effective temperature and tests a simple scale explanation. Use matched training seeds, interactions, initial network architecture and fixed entropy coefficient 0.1 at discount 0.99. The source successor $y_P$ is computed with an independent source simulator at the current state and action. Using the target successor here would telescope away the effect being tested. True termination uses zero continuation. Time limits bootstrap.
4. Evaluate deterministic actions with matched reset seeds. Report the discounted frozen source reward $(1-\gamma)\sum_t\gamma^t r_P(s_t,a_t)$ over the episode as `discounted`, its undiscounted version as `frozen` and the native environment score as `native`. The latter can change with the physics. For example, the forward velocity reward depends on the realized transition. These are task scores without an entropy bonus. PointMaze also records success. Direct BC, the reused expert and SAC trained on the native target task are reference policies. The last has privileged reward access and no optimality guarantee.
5. Average episodes per seed and shifts per seed before estimating uncertainty. `gain` is LS minus raw return, `source_gain` diagnoses approximate replanning on the source, and `low10_gain` compares the means of the lowest rounded-up 10% of shifted returns for each variant. With two or three targets this is the difference of minima. The scale report compares LS to scaled raw. Error bars are one standard error across independent seeds, blank for one seed. Inspect absolute scores in `by_seed.csv` alongside differences. A poor source expert or large source discrepancy weakens any transfer interpretation.

### Reward estimators

[learners.py](suite/learners.py) implements **local variants** under a common PyTorch and Stable-Baselines3 SAC protocol. Each variant is paired with its own LS adjustment. Budgets are matched within pairs. Methods have different requirements for source interactions. These are not official implementations or reproductions of published scores.

| Command name | Local implementation |
| --- | --- |
| `log` | Squashed Gaussian BC by maximum likelihood, then temperature times log density |
| `anchor` | Fit a potential making the BC log reward close to zero at the zero action using source replay |
| `maxent` | Alternate SAC and expert-minus-rollout reward ascent with a quadratic penalty on both sample sets |
| `airl` | [AIRL](https://arxiv.org/abs/1710.11248) style discriminator with state-action reward, potential and policy density. Export the reward head |
| `iq` | [IQ-Learn](https://arxiv.org/abs/2106.12142) inspired expert-only inverse soft Q with a chi-square term, a fitted soft value and a reparameterized actor. Export the implicit reward |
| `trirl` | [TRIRL](https://arxiv.org/abs/2605.11020) inspired one-history update. Fit a binary occupancy discriminator on the latest block, regress a corrected reward and use a reverse-KL SAC policy step with the preceding policy |

Use `python control.py --profile pilot --fit-only --worlds pendulum --out runs/fit` to inspect fitted norms before planning. Repeat without `--fit-only` to continue. Exact bitwise reproducibility across GPU hardware and library versions is not assumed.

## Checked examples

The [small reference bundle](reference/bench/) contains outputs at seed 2027 for `twins`, `shaping` and `solvers` only. Recreate them with `python bench.py --profile full --only twins shaping solvers --offline`. The junction grids coincide in pilot and full. Timings depend on the host. The checks used Python 3.12, NumPy 2.3.5, SciPy 1.17, Numba 0.68.1 and pandas 2.2.3. The physics smoke tests used PyTorch 2.7.1 on CPU.

[Open the junction demo locally after cloning](reference/bench/junction.html). At full swap BC chooses left with probability 0.9, LS with 0.5024 and the center for the two stated intentions with 0.5.

![Two intentions give the same source decisions and different target decisions](reference/bench/twins.png)

In this [single shaping instance](reference/bench/attack.csv) at $h=0.9$, the maximum change in action probability across the tested perturbations was 0.517 before projection and below $2\cdot 10^{-15}$ after projection. This checks invariance. A perfectly known unperturbed true reward is already optimal for itself.

![Source and target loss under equivalent reward perturbations](reference/bench/shaping.png)

The [solver table](reference/bench/solvers.csv) contains all 216 model/shift combinations. At $h=0.9$ the local solver rejected six of the 24 five-step runs. The left panel plots the median relative gap using successful runs for each method. The right panel records the rejection rate.

![Independent upper and lower bounds and local solver failures](reference/bench/solvers.png)
