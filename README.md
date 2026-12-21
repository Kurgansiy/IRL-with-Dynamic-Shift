# Which Reward Should Transfer?

**Minimax Inverse Reinforcement Learning under Dynamics Shifts**

[Read the manuscript](paper/main.pdf) · [LaTeX entry point](paper/main.tex) · [Appendix guide](paper/guide.tex)

An expert can have several compatible rewards. Those rewards explain exactly the same source policy but may prescribe different actions when the dynamics change. Which reward should a learner choose before seeing the new transition kernel?

This branch contains the theory-only version of the paper. The manuscript and its appendices build from the files in [paper](paper/) alone.

## Decision problem

The source is a finite, discounted, entropy-regularized Markov decision process. The learner knows the source kernel, temperature and discount. At deployment it observes the new kernel. The expert reward is unchanged and belongs to the set of compatible rewards with stationary second moment at most $M^2$.

The loss compares a decision with the policy that knows the true reward. The **excess** subtracts the smallest worst-case regret achievable by a policy that knows the target and the population ambiguity set. This separates the cost of reward ambiguity from the cost of estimation and committing to a policy or reward.

The least-squares (LS) reward minimizes the stationary second moment over all compatible rewards. It can be computed without the target or $M$. Its worst-case regret has the same quadratic leading term as the target minimax value. For arbitrary targets its worst-case regret is at most twice the minimax value. The paper gives conditions for a sharp cubic excess under small shifts and characterizes when this cost can be reduced.

## One trajectory, three decision classes

Let $N$ be the number of source state-action pairs, with $|\delta|\le h$ along a fixed direction of change. Table 1 compares minimax expected excess under two orders of evaluation. The fixed criterion uses one true reward across all samples. The adaptive criterion maximizes over compatible rewards separately for each realized decision. The shift is fixed before sampling in both cases.

| What transfers | Fixed reward | Adaptive reward |
| --- | --- | --- |
| BC, one policy | $N^{-1}+h^2$ | $N^{-1}+h^2$ |
| IRL, one reward with replanning | $N^{-1}+h^3$ | $N^{-1}+h/\sqrt{N}+h^3$ |
| Target, an arbitrary target-dependent decision | $N^{-1}$ | $N^{-1}+h/\sqrt{N}$ |

These orders use the compact mixing model in Section 4. The BC lower bound requires a nonzero first-order response. The IRL lower bound requires a nonzero cubic coefficient and the condition excluding a hidden correction. The fixed Target upper bound uses a simple positive leading eigenvalue throughout the parameter class. All three classes allow private randomization.

## Reading guide

| Question | Main text | Appendices |
| --- | --- | --- |
| Why learn a reward from an optimal expert? | Sections 1–2 | A–B |
| When does LS attain the minimax expansion? | Section 3 | B–E |
| What changes when the true reward is fixed before sampling? | Section 4 | J–P |
| How can we find an exact minimax decision for a known target? | Section 5 | F–I and Q–R |
| How can we estimate LS online and compare exact local constants? | Section 4 | S–V |
| What survives beyond finite spaces in two solvable models? | Section 6 | W |

The PDF has bookmarks and a linked appendix guide. The notation and assumption index follows the guide. Proofs are in the appendices.

## Build the PDF

Use a TeX installation with pdfLaTeX, BibTeX and latexmk. The ICML style and bibliography files are included. A full TeX Live installation supplies the remaining packages.

```sh
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The output is `paper/main.pdf`. The manuscript uses anonymous review mode. Authors should verify the mathematical arguments, bibliographic entries and AI disclosure before submission.
