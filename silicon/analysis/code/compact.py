"""Extract the sufficient inputs for the reported comparisons from full simulation files.

The maximum statistic D retains the full curve information only through its
score under the original pilot. Re-fitting Q needs the six counts per replicate.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from core import MODELS

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "protocol.json").read_text())


def scores(y, observed, pilot):
    cols = np.r_[0:6, 12:len(observed)]  # omit finite-only diagnostics
    mu = y[:pilot].mean(axis=0)[cols]
    sd = np.maximum(1., y[:pilot].std(axis=0, ddof=1)[cols])
    def statistic(x):
        return np.max(np.abs((x[..., cols] - mu) / sd), axis=-1)
    return statistic(y), statistic(observed)


def compact(root, target):
    payload = {}
    p = CONFIG["pilot"]
    for tag in CONFIG["panels"]:
        for model in MODELS + ["Pixel_permutation"]:
            rep = "pixel" if model == "Pixel_permutation" else "grain"
            key = f"{tag}_{model}"
            with np.load(root / f"raw/sim_{key}.npz") as bank:
                for scenario in (["primary", "guarded"] if model == "CSR" else ["primary"]):
                    y = bank[scenario]
                    obs = pd.read_csv(root / f"data/observed_{tag}_{rep}_{scenario}.csv").values[0]
                    if len(y) != sum(CONFIG[k] for k in ("pilot", "calibration", "evaluation")):
                        raise ValueError(f"Incomplete simulation bank for {key}")
                    d, d0 = scores(y, obs, p)
                    payload[f"{key}_{scenario}"] = np.r_[d0, d]
                    if scenario == "primary":
                        raw = np.vstack((obs[:6], y[:, :6]))
                        compact_y = raw.astype(np.uint16)
                        np.testing.assert_array_equal(compact_y, raw)
                        payload[key] = compact_y
            if model == "CSR":
                sampling = pd.read_csv(root / f"raw/sampling_{key}.csv", float_precision="round_trip")
                payload[f"{key}_distances"] = sampling.min_distance_px.to_numpy()
    np.savez_compressed(target, **payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=ROOT / "data/statistics.npz")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    compact(args.analysis, args.out)
