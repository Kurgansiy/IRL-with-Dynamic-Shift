"""CPU suite. Run from code/ with python bench.py --profile smoke."""

import os

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[key] = "1"
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from suite.common import checkpoint, metadata, save_json, seed_for
from suite.networks import CITIES, fetch

SUITES = ("twins", "shaping", "solvers", "phase", "coverage", "roads")
PRESETS = {
    "smoke": dict(
        models=2,
        repeats=48,
        sizes=[256, 65536],
        resolution=4,
        attack=32,
        solver_grid=[1, 16, 512],
        coverage_n=[16384, 32768],
        coverage_reps=16,
        coverage_models=1,
        cities=["toy"],
        visits=10,
        trials=8,
        groups=3,
        directions=4,
        levels=[0.001, 0.3],
    ),
    "pilot": dict(
        models=6,
        repeats=512,
        sizes=[256, 4096, 65536, 1048576],
        resolution=8,
        attack=256,
        solver_grid=[4, 64, 4096],
        coverage_n=[16384, 65536, 262144],
        coverage_reps=128,
        coverage_models=1,
        cities=["Anaheim", "Chicago-Sketch"],
        visits=100,
        trials=60,
        groups=6,
        directions=16,
        levels=[0.0005, 0.04, 0.3, 0.92],
    ),
    "full": dict(
        models=54,
        repeats=2048,
        sizes=[256, 1024, 4096, 16384, 65536, 262144, 1048576, 10000000],
        resolution=16,
        attack=1000,
        solver_grid=[24, 512, 16384],
        coverage_n=[16384, 65536, 262144, 1048576],
        coverage_reps=512,
        coverage_models=2,
        cities=CITIES,
        visits=500,
        trials=1250,
        groups=60,
        directions=64,
        levels=[0.0005, 0.01, 0.05, 0.2, 0.5, 0.92],
    ),
}


def job(folder, suite, config, cache, offline):
    from suite import report

    def run(path):
        args = config["params"]
        if suite == "twins":
            from suite import twins

            twins.run(path, **args)
        elif suite == "shaping":
            from suite import shaping

            shaping.run(path, **args)
        elif suite == "solvers":
            from suite import solvers

            solvers.run(path, **args)
        elif suite == "phase":
            from suite import phase

            phase.run(path, **args)
        elif suite == "coverage":
            from suite import coverage

            coverage.run(path, **args)
        elif suite == "roads":
            from suite import roads

            roads.run(path, cache=cache, offline=offline, **args)
            report.roads(path)

    folder.mkdir(parents=True, exist_ok=True)
    info = folder / "params.json"
    if info.exists() and json.loads(info.read_text()) != config:
        raise ValueError(f"Different inputs in {folder}. Choose a new --out directory.")
    save_json(info, config)
    return checkpoint(folder, config, run)


def jobs(p, seed, only):
    if "twins" in only:
        yield "twins", "", dict(smoke=p["attack"] < 100)
    if "shaping" in only:
        yield "shaping", "", dict(seed=seed, count=p["attack"])
    if "solvers" in only:
        models, steps, angles = p["solver_grid"]
        yield "solvers", "", dict(seed=seed, models=models, steps=steps, angles=angles)
    if "roads" in only:
        for city in p["cities"]:
            yield (
                "roads",
                city,
                dict(
                    seed=seed_for(seed, city),
                    city=city,
                    **{k: p[k] for k in ["visits", "trials", "groups", "directions", "levels"]},
                ),
            )
    if "phase" in only:
        for i in range(p["models"]):
            yield (
                "phase",
                f"model_{i:03d}",
                dict(
                    seed=seed,
                    index=i,
                    sizes=p["sizes"],
                    repeats=p["repeats"],
                    resolution=p["resolution"],
                ),
            )
    if "coverage" in only:
        for i in range(p["coverage_models"]):
            for n in p["coverage_n"]:
                yield (
                    "coverage",
                    f"model_{i:03d}_n{n}",
                    dict(seed=seed, index=i, n=n, repeats=p["coverage_reps"]),
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PRESETS, default="smoke")
    parser.add_argument("--only", choices=SUITES, nargs="+", default=SUITES)
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 4))
    parser.add_argument("--out", type=Path, help="Root folder, defaults to runs/bench/PROFILE-seed")
    parser.add_argument("--cache", type=Path, default=Path("runs/transport"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--download", action="store_true", help="Only fetch/verify selected TNTP inputs"
    )
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--cities", nargs="+", choices=CITIES + ["toy"])
    parser.add_argument("--report-only", action="store_true")
    for key in ["models", "repeats", "trials", "groups", "visits", "coverage-reps"]:
        parser.add_argument("--" + key, type=int)
    args = parser.parse_args()
    p = PRESETS[args.profile].copy()
    for k in p:
        value = getattr(args, k, None)
        if value is not None:
            p[k] = value
    if (
        args.workers < 1
        or args.seed < 0
        or min(p[k] for k in ("models", "trials", "visits", "groups")) < 1
        or min(p["coverage_reps"], p["repeats"]) < 4
    ):
        parser.error("Require positive counts, nonnegative seed and at least four repeats.")
    p["cities"] = list(dict.fromkeys(p["cities"]))
    if args.download:
        for city in p["cities"]:
            if city != "toy":
                print(city, fetch(city, args.cache, args.offline))
        return
    out = args.out or Path("runs/bench") / f"{args.profile}-{args.seed}"
    meta = metadata()
    cfg = dict(profile=args.profile, seed=args.seed, settings=p, code=meta["code_sha256"])
    manifest = out / "run.json"
    if manifest.exists() and json.loads(manifest.read_text())["config"] != cfg:
        parser.error(f"{out} already has a different configuration or code revision. Use --out.")
    if not manifest.exists():
        save_json(manifest, {"config": cfg, "environment": meta, "command": sys.argv})
    tasks = [
        (out / suite / sub, suite, {"code": cfg["code"], "params": params}, args.cache, args.offline)
        for suite, sub, params in jobs(p, args.seed, args.only)
    ]
    print(f"{out}   {len(tasks)} units   {args.workers} worker(s)", flush=True)
    failures = []
    if not args.report_only:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(job, *task): task[0] for task in tasks}
            for j, future in enumerate(as_completed(futures), 1):
                folder = futures[future]
                try:
                    print(f"[{j}/{len(tasks)}] {folder}   {future.result()}", flush=True)
                except Exception as e:
                    import traceback

                    failures.append(str(folder))
                    print(f"FAILED {folder}: {e}", file=sys.stderr, flush=True)
                    traceback.print_exc()
    from suite import report

    for suite in args.only:
        folders = [t[0] for t in tasks if t[1] == suite]
        missing = [d for d in folders if not (d / "complete.json").exists()]
        if missing:
            failures.extend(map(str, missing))
            continue
        if suite in ("phase", "coverage"):
            getattr(report, "phases" if suite == "phase" else "coverage")(folders, out / suite)
        if suite == "roads" and args.report_only:
            for folder in folders:
                report.roads(folder)
    if failures:
        raise SystemExit(
            "Incomplete units, rerun the same command to resume: " + ", ".join(sorted(set(failures)))
        )
    print(f"Completed {', '.join(args.only)} in {out}")


if __name__ == "__main__":
    main()
