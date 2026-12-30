from pathlib import Path
import numpy as np
from simulate import DENSE_INTENSITIES
import pandas as pd
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]


def fitted_ks(samples):
    """Two-sided KS distance after fitting both Normal parameters in each row."""
    n = samples.shape[1]
    scales = samples.std(axis=1, ddof=1)
    if np.any(scales == 0):
        raise ValueError("A constant sample cannot be fitted with a nondegenerate Normal law")
    ordered = np.sort((samples - samples.mean(axis=1)[:, None]) / scales[:, None], axis=1)
    probabilities = ndtr(ordered)
    grid = np.arange(n) / n
    return np.maximum((grid + 1/n - probabilities).max(axis=1),
                      (probabilities - grid).max(axis=1))


def run():
    draws = pd.read_csv(ROOT / 'data/synthetic_trials.csv.gz').query("phase == 'dense' and n == 100")
    assert tuple(sorted(draws.intensity.unique())) == DENSE_INTENSITIES
    n, B = 200, 19999
    rng = np.random.default_rng(20261117)
    # The fitted statistic is location-scale invariant, so each group has the same null law.
    ref = np.concatenate([fitted_ks(rng.normal(size=(min(500, B - i), n)))
                          for i in range(0, B, 500)])
    output = []
    for intensity, group in draws.groupby('intensity'):
        assert len(group) == n
        for regime, prefix in [('Non-monotone', 'NM'), ('Monotone', 'M')]:
            y = group[[f'{prefix}{i}' for i in (1, 2, 3)]].to_numpy()
            for j, values in enumerate([*y.T, y.sum(axis=1)]):
                distance = p = np.nan
                if np.ptp(values):
                    distance = fitted_ks(values[None, :])[0]
                    p = (1 + np.count_nonzero(ref >= distance)) / (B + 1)
                output.append((intensity, regime, ['Y1','Y2','Y3','sum'][j], n, B, distance, p))
    pd.DataFrame(output, columns=['intensity','regime','projection','n_trials','B','KS','p_boot']
                 ).to_csv(ROOT / 'data/dense_normality.csv', index=False)


if __name__ == '__main__':
    run()

