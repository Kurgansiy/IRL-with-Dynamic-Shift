"""Pinned public TNTP inputs, including an offline cache mode."""

import hashlib
import json
import time
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from .common import writing

REVISION = "d1639b4ef218c17928ba573e806ddf8ba5e7ae6d"
URL = f"https://raw.githubusercontent.com/bstabler/TransportationNetworks/{REVISION}/"
FILES = {
    "Anaheim/Anaheim_net.tntp": "99933b415e9500b13907829c37a43cfa9141714fad5af279081e28e5f9356f9a",
    "Austin/Austin_net.tntp": "349a324f6b47c8d7bfabb171b1db56e8ef5803432a6f7e41d421aa646f623041",
    "Barcelona/Barcelona_net.tntp": "74ea13010beca70c641417c38bc900d6d7a2a600f23f18f76e417f7090c69bbd",
    "Chicago-Sketch/ChicagoSketch_net.tntp": "4396bff6101cb5ad3edaf0eb5b9aec051055cb7f0d85be907d24b43f98bf0027",
    "Chicago-Sketch/ChicagoSketch_node.tntp": "21e7f3a0f033ad731ba9e7424607fcddea105c0fb3571410307839d3972393f1",
    "Anaheim/anaheim_nodes.geojson": "09467725693e40b1aad64dbb27520c78967271cf0000bce01eb607b0dda63161",
    "Berlin-Center/berlin-center_net.tntp": "324801e4d49485cfaa3641ed54250bf1764c925e7324bf2685ecef191a1badfd",
    "Berlin-Center/berlin-center_node.tntp": "a838375c7cf8c45c2b446c109bc3cb0814a9743c7a55b45937619ad73cd750dd",
}
CITIES = sorted({file.split("/")[0] for file in FILES})


def fetch(city, cache, offline):
    if city not in CITIES:
        raise ValueError(city)
    result = {}
    for name, digest in FILES.items():
        if not name.startswith(city + "/"):
            continue
        path = Path(cache) / Path(name).name
        if not path.exists():
            if offline:
                raise FileNotFoundError(f"Missing {path}. Run bench.py --download first.")
            for attempt in range(3):
                try:
                    with urlopen(URL + name, timeout=60) as handle:
                        blob = handle.read()
                    if hashlib.sha256(blob).hexdigest() != digest:
                        raise ValueError(f"Unexpected file at {URL + name}")
                    with writing(path, True) as out:
                        out.write(blob)
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(2**attempt)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Bad SHA-256 for {path}. Check cache before retrying.")
        result["net" if "_net." in name else "nodes"] = path
    return result


def network(city, cache, offline):
    """Keep all directed roads including parallel edges. Give sinks a wait action."""
    if city == "toy":
        n = 20
        i = np.arange(n)
        xy = np.column_stack([np.cos(2 * np.pi * i / n), np.sin(2 * np.pi * i / n)])
        return (
            np.repeat(i, 3),
            ((i[:, None] + [-1, 1, 3]) % n).ravel(),
            np.tile([1.0, 1.2, 2.0], n) + np.repeat(0.3 * np.sin(i), 3),
            xy,
        )
    paths = fetch(city, cache, offline)
    lines = paths["net"].read_text().splitlines()

    def meta(key):
        return int(next(x for x in lines if key in x).split(">")[-1].split()[0])

    n = meta("<NUMBER OF NODES>")
    rows = [r.split() for r in lines if r.strip() and r.strip()[0].isdigit()]
    if len(rows) != meta("<NUMBER OF LINKS>"):
        raise ValueError(f"TNTP edge count mismatch in {city}")
    roads = [(int(s) - 1, int(t) - 1, float(free)) for s, t, _, _, free, *_ in rows]
    sources = {s for s, _, _ in roads}
    roads.extend((s, s, 1.0) for s in range(n) if s not in sources)
    s, t, travel = np.asarray(sorted(roads)).T
    if min(s.min(), t.min()) < 0 or max(s.max(), t.max()) >= n:
        raise ValueError("Expected one-based TNTP node identifiers")
    xy = np.full((n, 2), np.nan)
    if "nodes" in paths:
        nodes = paths["nodes"]
        if nodes.suffix == ".geojson":
            features = json.loads(nodes.read_text())["features"]
            for point in features:
                xy[int(point["properties"]["id"]) - 1] = point["geometry"]["coordinates"]
        else:
            for line in nodes.read_text().splitlines():
                if line.strip() and line.strip()[0].isdigit():
                    j, x, y, *_ = line.split()
                    xy[int(j) - 1] = float(x), float(y)
    return s.astype(int), t.astype(int), travel, xy
