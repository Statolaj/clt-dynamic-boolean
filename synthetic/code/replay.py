"""Verify one seeded realization per design point against the archived counts."""
import pandas as pd
import numpy as np
from simulate import ROOT, batch, jobs


def check():
    df = pd.read_csv(ROOT/"data/synthetic_trials.csv.gz")
    index = ["n", "model", "parameter", "phase", "intensity", "replicate"]
    df = df.set_index(index, verify_integrity=True)
    total = 0
    for n, setting, phase, intensity, start, end in jobs():
        if start:
            continue
        row = batch((n, setting, phase, intensity, 0, 1))[0]
        np.testing.assert_array_equal(df.loc[row[:6]].values, row[6:])
        total += 1
    print(f"Matched all six counts in {total} seeded realizations.")


if __name__ == "__main__":
    check()
