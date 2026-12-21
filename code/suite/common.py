"""Atomic artifacts, deterministic random streams and a small plotting style."""

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np


def seed_for(seed, *names):
    label = json.dumps([seed, *names], sort_keys=True).encode()
    return int.from_bytes(hashlib.sha256(label).digest()[:4], "little")


def metadata():
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted([*root.glob("*.py"), *root.glob("suite/*.py"), *root.glob("shift/*.py")]):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    packages = {}
    for name in (
        "numpy",
        "matplotlib",
        "scipy",
        "networkx",
        "numba",
        "torch",
        "mujoco",
        "gymnasium",
        "gymnasium-robotics",
        "stable-baselines3",
        "pandas",
        "imageio",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return dict(
        python=sys.version,
        platform=platform.platform(),
        packages=packages,
        code_sha256=digest.hexdigest(),
    )


@contextmanager
def writing(path, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        kwargs = {} if binary else dict(encoding="utf8", newline="")
        with tmp.open("wb" if binary else "w", **kwargs) as file:
            yield file
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_json(path, data):
    with writing(path) as f:
        json.dump(data, f, sort_keys=True, indent=2, allow_nan=False, default=str)
        f.write("\n")


def save_arrays(path, **data):
    with writing(path, True) as f:
        np.savez_compressed(f, **data)


def save_csv(path, rows):
    rows = iter(rows)
    first = next(rows)
    with writing(path) as f:
        writer = csv.DictWriter(f, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def checkpoint(folder, config, function):
    """A marker is committed only after all files in this unit have been saved."""
    folder = Path(folder)
    done = folder / "complete.json"
    if done.exists():
        if json.loads(done.read_text())["config"] != config:
            raise ValueError(f"Settings or code changed for {folder}. Use a new --out.")
        return "reused"
    folder.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    function(folder)
    elapsed = perf_counter() - start
    save_json(done, dict(config=config, seconds=elapsed))
    return f"{elapsed:.1f}s"


def pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelcolor": "#1c3250",
            "axes.edgecolor": "#b2c0cc",
            "text.color": "#1c3250",
            "legend.frameon": False,
            "xtick.color": "#495f72",
            "ytick.color": "#495f72",
        }
    )
    return plt


COLORS = ["#106c70", "#c05633", "#4856a3", "#bd8b19", "#614772", "#687887"]


def save_fig(fig, path):
    for ext in ("png", "pdf"):
        with writing(Path(path).with_suffix("." + ext), True) as f:
            fig.savefig(f, format=ext, dpi=175, bbox_inches="tight")
    pyplot().close(fig)
