"""Reproduce the dynamics-shift benchmarks. See README.md for the estimands."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from shift.compact import Compact
from shift.experiment import Evaluation, compatible_sweep, population, sampling, summarize
from shift.gaussian import LinearGaussian
from shift.tabular import Routing


def save_csv(folder, name, rows):
    with (folder / name).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "runs" / "default")
    parser.add_argument("--model", choices=["all", "routing", "gaussian", "compact"], default="all")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--repeats", type=int, default=64)
    parser.add_argument("--sizes", type=int, nargs="+", default=[128, 512, 2048, 8192, 32768])
    parser.add_argument("--shift", type=float, default=0.40,
                        help="Target shift for finite samples and the reward slice.")
    parser.add_argument("--routing-budget", type=float, default=0.50)
    parser.add_argument("--gaussian-budget", type=float, default=0.75)
    parser.add_argument("--compact-radius", type=float, default=0.30)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.seed < 0 or args.repeats < 2 or min(args.sizes) < 32:
        parser.error("Require seed >= 0, repeats >= 2 and sizes >= 32.")
    if not -0.5 <= args.shift <= 0.5:
        parser.error("Use a shift in [-0.5, 0.5].")
    if not all(0 < m < np.inf for m in [args.routing_budget, args.gaussian_budget, args.compact_radius]):
        parser.error("Budgets and radius must be positive and finite.")
    args.sizes = sorted(set(args.sizes))
    return args


def main():
    args = parse_args()
    models = [Routing(budget=args.routing_budget), LinearGaussian(budget=args.gaussian_budget),
              Compact(radius=args.compact_radius)]
    sweep, slices, samples, configs = [], [], [], []
    # The near-zero points are also used to examine the local minimax expansion.
    shifts = sorted(set(np.round(np.linspace(-0.5, 0.5, 41), 6))
                    | {0.001, 0.002, 0.005, 0.01, args.shift})
    for i, model in enumerate(models):
        if args.model not in ("all", model.name):
            continue
        expert = model.optimum(model.truth(), 0.0)
        target = Evaluation(model, expert, args.shift)
        sweep.extend(population(model, expert, shifts))
        slices.extend(compatible_sweep(target))
        samples.extend(sampling(target, args.sizes, args.repeats, args.seed + i))
        configs.append(dict(**asdict(model), seed=args.seed+i))
        print(f"\n{model.name}    shift = {args.shift:+.3f}    population")
        if isinstance(model, Routing):
            print(f"Bellman coefficient = {model.local_coefficient(expert):.8f}")
        print("method         fixed       worst      excess    log control")
        for row in sweep:
            if row["model"] == model.name and row["shift"] == args.shift:
                print(f"{row['method']:10s} {row['fixed']:10.6f}  {row['worst']:10.6f}"
                      f"  {row['excess']:10.6f}  {row['log_control']:10.6f}")
    summary = summarize(samples)
    print("\nPaired BC minus LS on the fixed reward (positive favors LS)")
    for row in summary:
        if row["metric"] == "fixed" and row["method"] == "log_minus_ls":
            print(f"{row['model']:10s}  N={row['n']:6d}    {row['mean']:+.6f}"
                  f"   SE {row['se']:.6f}")

    args.out.mkdir(parents=True, exist_ok=True)
    save_csv(args.out, "population.csv", sweep)
    save_csv(args.out, "compatible.csv", slices)
    save_csv(args.out, "samples.csv", samples)
    save_csv(args.out, "summary.csv", summary)
    config = dict(models=configs, sizes=args.sizes, repeats=args.repeats, shift=args.shift)
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf8")
    if not args.no_plots:
        from shift.plots import plot_results
        plot_results(args.out, sweep, slices, summary, args.shift)
    print(f"\nResults in {args.out}")


if __name__ == "__main__":
    main()
