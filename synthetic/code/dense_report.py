"""Rebuild both high-intensity figures, both LaTeX tables and the dense CSVs."""
from pathlib import Path
import numpy as np
from simulate import DENSE_INTENSITIES
import pandas as pd
from scipy import stats
from extended_figures import dense_figures
from dense_normality import run

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / 'tables'
DATA = ROOT / 'data'
REGIMES = [('M', 'Monotone'), ('NM', 'Non-monotone')]


def report(plot=True):
    TABLES.mkdir(exist_ok=True)
    (ROOT / 'figures').mkdir(exist_ok=True)
    draws = pd.read_csv(DATA / 'synthetic_trials.csv.gz').query("phase=='dense'")
    assert draws.n.eq(100).all() and len(draws) == 600
    for intensity in DENSE_INTENSITIES:
        assert sorted(draws.loc[draws.intensity==intensity, 'replicate']) == list(range(200))
    draws.to_csv(DATA / 'dense_trials_n100.csv', index=False)
    run()
    tests = pd.read_csv(DATA / 'dense_normality.csv').set_index(['intensity','regime','projection'])
    if plot:
        dense_figures(draws)
    late, ks, summary = [], [], []
    for lam, group in draws.groupby('intensity'):
        entries = [f'{lam:g}']
        for prefix, regime in REGIMES:
            y = group[[f'{prefix}{i}' for i in (1,2,3)]].to_numpy()
            entries.extend([f'{y[:,2].mean():.3f}', str(np.count_nonzero(y[:,2]==1))])
            row = [regime, f'{lam:g}']
            for j, v in enumerate([*y.T, y.sum(axis=1)]):
                key = ['Y1','Y2','Y3','sum'][j]
                result = tests.loc[lam, regime, key]
                if v.std(ddof=1):
                    z = (v-v.mean())/v.std(ddof=1)
                    assert np.isclose(stats.kstest(z,'norm').statistic, result.KS)
                    row.extend([f'{result.KS:.3f}', f'{result.p_boot:.5f}'])
                else:
                    assert pd.isna(result.KS) and pd.isna(result.p_boot)
                    row.extend(['--','--'])
                if j < 3:
                    summary.append((regime,lam,j+1,v.mean(),np.median(v),v.std(ddof=1),
                                    np.mean(v<=1),result.KS))
            ks.append(' & '.join(row)+r' \\')
        late.append(' & '.join(entries)+r' \\')
    pd.DataFrame(summary,columns=['regime','intensity','coordinate','mean','median','sd',
                                 'fraction_at_most_one','ks_to_fitted_normal']).to_csv(DATA/'dense.csv',index=False)
    (TABLES/'late_rows.tex').write_text('\n'.join(late)+'\n')
    (TABLES/'ks_rows.tex').write_text('\n'.join(ks)+'\n')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-plots", action="store_true")
    report(not parser.parse_args().skip_plots)
