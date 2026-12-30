"""Write the compressed, per-replicate CSV equivalents of the three pixel banks."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
import pandas as pd
from core import columns

ROOT = Path(__file__).resolve().parents[1]


def export(tag):
    config = json.loads((ROOT / 'protocol.json').read_text())
    phases = np.repeat(['pilot', 'calibration', 'evaluation'], [config[k] for k in ('pilot', 'calibration', 'evaluation')])
    with np.load(ROOT / f'raw/sim_{tag}_Pixel_permutation.npz') as banks:
        for scenario in ('primary', 'guarded', 'coarse4'):
            grid = pd.read_csv(ROOT / f'data/grid_{tag}_pixel_{scenario}.csv').u
            frame = pd.DataFrame(banks[scenario], columns=columns(grid))
            frame.insert(0, 'replicate', np.arange(len(frame)))
            frame.insert(1, 'phase', phases)
            frame.to_csv(ROOT / f'raw/statistics_{tag}_Pixel_permutation_{scenario}.csv.gz', index=False,
                         compression={'method': 'gzip', 'compresslevel': 4, 'mtime': 0})


if __name__ == '__main__':
    settings = json.loads((ROOT / 'protocol.json').read_text())
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(export, settings['panels']))
