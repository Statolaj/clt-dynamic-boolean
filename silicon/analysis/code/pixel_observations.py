"""Observed barcodes via union-find on closed squares and the planar complement."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from clock import pixel_arrivals
from core import T, summary_diagrams

ROOT = Path(__file__).resolve().parents[1]


def barcode(field, dimension):
    height, width = field.shape
    times = field.ravel()
    outside = times.size
    parent = np.full(outside + 1, -1, dtype=int)
    parent[outside] = outside
    birth = np.append(times, np.inf)
    order = np.argsort(times, kind="stable")
    offsets = [(0, -1), (0, 1), (-1, 0), (1, 0)]
    if dimension == 0:
        offsets += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    else:
        order = order[::-1]
    bars = []

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in order:
        time = times[i]
        row, col = divmod(i, width)
        parent[i] = i
        neighbours = [(row + dy) * width + col + dx for dy, dx in offsets
                      if 0 <= row + dy < height and 0 <= col + dx < width]
        if dimension == 1 and (row in (0, height - 1) or col in (0, width - 1)):
            neighbours.append(outside)
        for j in neighbours:
            if parent[j] < 0:
                continue
            u, v = root(i), root(j)
            if u == v:
                continue
            if (dimension == 0 and birth[u] > birth[v]) or (dimension == 1 and birth[u] < birth[v]):
                u, v = v, u
            interval = (birth[v], time) if dimension == 0 else (time, birth[v])
            if interval[0] < interval[1]:
                bars.append(interval)
            parent[v] = u
    if dimension == 0:
        bars.append((birth[root(0)], np.inf))
    return np.asarray(bars, dtype=float).reshape(-1, 2)


if __name__ == "__main__":
    data = ROOT / "data"
    config = json.loads((ROOT / "protocol.json").read_text())
    for tag, settings in config["panels"].items():
        gray = np.load(data / f"gray_{tag}.npy")
        primary = pixel_arrivals(gray)
        margin = settings["guard_px"] // 2
        h, w = gray.shape
        minima = gray[:h//4*4, :w//4*4].reshape(h//4, 4, w//4, 4).min(axis=(1, 3))
        coarse = T * rankdata(minima, method="max").reshape(minima.shape) / minima.size
        for name, field in [("primary", primary), ("guarded", primary[margin:-margin, margin:-margin]), ("coarse4", coarse)]:
            stem = f"{tag}_pixel_{name}"
            grid = pd.read_csv(data / f"grid_{stem}.csv", float_precision="round_trip").u
            bars = [barcode(field, dim) for dim in (0, 1)]
            expected = pd.read_csv(data / f"observed_{stem}.csv").iloc[0]
            np.testing.assert_array_equal(summary_diagrams(bars, grid.to_numpy()), expected)
            triples = [(dim, b, d) for dim, pairs in enumerate(bars) for b, d in pairs]
            pd.DataFrame(triples, columns=["dimension", "birth", "death"]).to_csv(data / f"diagram_{stem}.csv", index=False)
        if tag == "3":
            np.save(data / "filtration_3_pixel_primary.npy", primary)
    print("Verified 18 observed pixel barcodes against the test vectors on every event grid.")
