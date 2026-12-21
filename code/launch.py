"""Run reproducible CPU and/or neural benchmarks, with one log per job."""

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue

from suite.protocol import METHODS, SETTINGS, SHIFTS

HERE = Path(__file__).resolve().parent


def budget(profile, worlds, methods, nseeds, scaled):
    p = SETTINGS[profile]
    shifts = sum(len(SHIFTS[w]) for w in worlds)
    per_world = p["expert"] + len(set(methods) & {"airl", "maxent", "trirl"}) * (
        p["warmup"] + p["rounds"] * p["block"]
    )
    fits = shifts * (1 + len(methods) * (2 + scaled))
    return nseeds * fits, nseeds * (fits * p["replan"] + per_world * len(worlds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=SETTINGS, default="smoke")
    parser.add_argument("--stage", choices=["all", "cpu", "control"], default="all")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--cache", type=Path, default=HERE / "runs/transport")
    parser.add_argument("--worlds", nargs="+", choices=SHIFTS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument(
        "--devices", nargs="+", default=["cpu"], help="One parallel job per entry. Devices may repeat."
    )
    parser.add_argument("--seeds", type=int, nargs="+", help="Independent control seeds")
    parser.add_argument("--no-scale-control", action="store_true")
    parser.add_argument("--frames", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("Expected a positive worker count.")
    out = args.out.resolve() if args.out else HERE / "runs/all" / args.profile
    profile = args.profile
    defaults = dict(smoke=["pendulum"], pilot=["pointmaze", "halfcheetah"], full=list(SHIFTS))
    worlds = list(dict.fromkeys(args.worlds or defaults[profile]))
    seeds = list(dict.fromkeys(args.seeds or (range(2027, 2032) if profile == "full" else [2027])))
    if min(seeds) < 0 or max(seeds) >= 2**32:
        parser.error("Seeds must lie in [0, 2**32).")
    methods = list(dict.fromkeys(args.methods))
    scale = not args.no_scale_control
    logs = out / "logs"
    failures = []
    env = {
        **os.environ,
        "MPLBACKEND": "Agg",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    print(f"{profile}   {out}", flush=True)
    if args.stage != "control":
        print(f"CPU   Exact examples, local checks and six suites   {args.workers} workers", flush=True)
    if args.stage != "cpu":
        fits, steps = budget(profile, worlds, methods, len(seeds), scale)
        print(f"Control   {worlds}   seeds {seeds}   {methods}   RMS control {scale}", flush=True)
        print(
            f"{len(worlds) * len(seeds)} jobs on {args.devices}   {fits:,} replans   "
            f"{steps:,} SAC training steps before reuse (excludes demos and evaluation)",
            flush=True,
        )
    if args.dry_run:
        return
    logs.mkdir(parents=True, exist_ok=True)

    def call(label, *cmd):
        start = time.monotonic()
        path = logs / (label + ".log")
        print("Starting", label, "->", path, flush=True)
        with path.open("a", encoding="utf8") as f:
            command = [sys.executable, "-u", *map(str, cmd)]
            print("\n", time.ctime(), command, file=f, flush=True)
            result = subprocess.run(command, cwd=HERE, env=env, stdout=f, stderr=subprocess.STDOUT)
        state = "FAILED" if result.returncode else "Completed"
        print(f"{state}   {label}   {time.monotonic() - start:.1f}s", flush=True)
        if result.returncode:
            failures.append(label)
        return result.returncode == 0

    if args.stage != "control":
        from suite.common import checkpoint, metadata

        exact = out / "exact"

        def run_exact(root):
            opts = ["--repeats", "4", "--sizes", "128", "512"] if profile == "smoke" else []
            results = [
                call("exact", "run.py", "--out", root, *opts),
                call("cubic", "check_cubic.py"),
                call("newton", "check_newton.py"),
                call("online", "check_online.py", "--plot", root / "critical.pdf"),
            ]
            if not all(results):
                raise RuntimeError("See logs for the numerical checks")

        try:
            print(
                "Reference experiments",
                checkpoint(exact, dict(profile=profile, code=metadata()["code_sha256"]), run_exact),
            )
        except RuntimeError as e:
            print(e, flush=True)
        call(
            "bench",
            "bench.py",
            "--profile",
            profile,
            "--workers",
            args.workers,
            "--out",
            out / "bench",
            "--cache",
            args.cache.resolve(),
            *(["--offline"] if args.offline else []),
        )
    if args.stage != "cpu":
        pending = Queue()
        for seed in seeds:
            for world in worlds:
                pending.put((world, seed))

        def worker(device):
            while True:
                try:
                    name, seed = pending.get_nowait()
                except Empty:
                    return
                call(
                    f"{name}_{seed}",
                    "control.py",
                    "--profile",
                    profile,
                    "--worlds",
                    name,
                    "--seeds",
                    seed,
                    "--methods",
                    *methods,
                    "--device",
                    device,
                    "--out",
                    out / "control",
                    "--no-report",
                    *(["--scale-control"] if scale else []),
                    *(["--frames"] if args.frames else []),
                )

        with ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
            list(pool.map(worker, args.devices))
        call("aggregate", "control.py", "--out", out / "control", "--report-only")
    if failures:
        raise SystemExit(f"Incomplete jobs {failures}. See {logs} and rerun to resume.")
    print(f"Completed   {out}", flush=True)


if __name__ == "__main__":
    main()
