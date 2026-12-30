"""Recompute image tests, pilot sensitivity and separation from numerical summaries."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import chi2
from compact import CONFIG, ROOT
from core import MODELS, summary_diagrams
from disk_backend import disk_nerve

REF = ROOT.parent / "reference"
P, B, E = (CONFIG[k] for k in ("pilot", "calibration", "evaluation"))
PIXEL = "Pixel_permutation"
CAL = slice(P, P+B)


def holm(values):
    order = np.argsort(values)
    result = np.empty(len(values))
    adjusted = np.asarray(values)[order] * np.arange(len(order), 0, -1)
    result[order] = np.minimum(1, np.maximum.accumulate(adjusted))
    return result


def quadratic(pilot, values):
    """Truncate the empirical covariance as in Section 7.1."""
    w, v = np.linalg.eigh(np.cov(pilot, rowvar=False))
    use = w > max(1e-10, w.max()*1e-8)
    basis = v[:, use] / np.sqrt(w[use])
    return int(use.sum()), np.sum(((values - pilot.mean(axis=0)) @ basis)**2, axis=1)


def tail(calibration, scores):
    # Include scores differing by roundoff at ties of the discrete counts.
    tol = 32 * np.finfo(float).eps * np.maximum(1., np.abs(scores))
    below = np.searchsorted(np.sort(calibration), scores - tol, side="left")
    return (len(calibration) + 1 - below) / (len(calibration) + 1)


def global_p(d):
    return (1 + np.count_nonzero(d[1:][CAL] >= d[0])) / (B+1)


def run(archive, target):
    target.mkdir(exist_ok=True, parents=True)
    results, pilots, distances, guarded = [], [], [], []
    with np.load(archive, allow_pickle=False) as data:
        for tag, panel in CONFIG["panels"].items():
            minutes = float(tag)
            cat = pd.read_csv(REF / f"particles_{tag}.csv", float_precision="round_trip")
            xy = cat[["x_px", "y_px"]].values
            n = len(xy)
            bars = disk_nerve(xy, cat.raw_radius_px.values, cat.arrival.values)
            observed = summary_diagrams(bars, np.array([CONFIG["T"]]))[:6]
            min_dist = data[f"{tag}_CSR_distances"][CAL]
            close = int((min_dist < .75*2.8*np.sqrt(2)).sum())
            floor = .6*np.sqrt(panel["width"]*panel["height"]/n)
            distances.append((minutes, n, pdist(xy).min(), close, 100*close/B, floor))
            guarded.append((minutes, global_p(data[f"{tag}_CSR_guarded"])))
            for model in MODELS + [PIXEL]:
                key = f"{tag}_{model}"
                y = data[key].astype(float)
                assert y.shape == (1+P+B+E, 6)
                if model != PIXEL:
                    np.testing.assert_array_equal(y[0], observed)
                trials = y[1:]
                rank, q = quadratic(trials[:P], y)
                p_mc = tail(q[1:][CAL], q)
                rejected = q[-E:] > chi2.ppf(.95, rank)
                d = global_p(data[key+"_primary"])
                results.append((minutes, model, d, p_mc[0], chi2.sf(q[0], rank), rank,
                                np.mean(p_mc[-E:] <= .05), np.mean(rejected),
                                np.sum(rejected & (y[-E:, 3] > 0)),
                                np.sum(trials[CAL, 2] == 1)))
                if model not in ("CSR", PIXEL):
                    continue
                # Pilot 0 is the original pilot. Pilots 1..19 use calibration data.
                for i in range(20):
                    block = trials[i*P:(i+1)*P]
                    r, z = quadratic(block, trials[-E:])
                    pilots.append((minutes, model, i, r, int((z > chi2.ppf(.95, r)).sum())))
    df = pd.DataFrame(results, columns=["etch_min","reference","p_MC_D","p_MC_Q","p_G_Q",
        "covariance_rank","size_MC_Q","size_G_Q","G_rejections_with_first_loop","calibration_Y3_eq_1"])
    for family, mask in [("disk30", df.reference != PIXEL), ("CSR6", df.reference == "CSR"),
                         ("pixel6", df.reference == PIXEL)]:
        for column in ("p_MC_D","p_MC_Q","p_G_Q"):
            df.loc[mask, f"{column}_holm_{family}"] = holm(df.loc[mask, column])
    pilots = pd.DataFrame(pilots, columns=["etch_min","reference","pilot","rank","rejections"])
    pilots["percent"] = pilots.rejections * 100/E
    extra = pilots[pilots.pilot > 0].groupby(["etch_min","reference"])
    sensitivity = extra.percent.agg(["min","median","max"]).join(extra["rank"].value_counts().unstack(fill_value=0))
    dist = pd.DataFrame(distances, columns=["etch_min","N","minimum_px","close_pairs_CSR_draws",
                                            "percent","lattice_minimum_px"])
    dist["holm_lattice"] = df[df.reference == "Perturbed_lattice"].p_MC_D_holm_disk30.values
    dist.to_csv(target/"separation.csv", index=False)
    pd.DataFrame(guarded, columns=["etch_min","inner_p_MC_D"]).to_csv(target/"guarded.csv", index=False)
    pilots.to_csv(target/"all_pilots.csv", index=False)
    sensitivity.to_csv(target/"pilot_sensitivity.csv")
    df.to_csv(target/"image_tests.csv", index=False)
    expected = pd.read_csv(REF/"image_pvalues.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(df[expected.columns], expected, check_exact=False, atol=0, rtol=1e-10)
    print("All 36 sets of image p-values, ranks and MC rejection rates agree.")
    print(sensitivity.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=REF/"statistics.npz")
    parser.add_argument("--out", type=Path, default=ROOT/"data")
    args = parser.parse_args()
    run(args.archive, args.out)
