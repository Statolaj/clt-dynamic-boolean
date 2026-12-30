"""Validate the observed shared marks, guarded geometry, and every simulation bank."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from clock import centre_marks
from core import MODELS, T, bar_count, simulate, summary_diagrams
from disk_backend import disk_nerve

ROOT = Path(__file__).resolve().parents[1]
config = json.loads((ROOT / 'protocol.json').read_text())
data = ROOT / 'data'
h1_counts = []
terminal_h0 = []
draws = sum(config[k] for k in ('pilot', 'calibration', 'evaluation'))
for panel_index, (tag, settings) in enumerate(config['panels'].items()):
    cat = pd.read_csv(data / f'particles_{tag}.csv', float_precision='round_trip')
    xy = cat[['x_px', 'y_px']].to_numpy()
    radii = cat.raw_radius_px.to_numpy()
    marks = centre_marks(np.load(data / f'gray_{tag}.npy'), xy)
    np.testing.assert_array_equal(marks, cat.arrival)
    grid = np.unique(np.r_[0., marks, T])
    bars = disk_nerve(xy, radii, marks)
    margin, w, h = (settings[k] for k in ('guard_px', 'width', 'height'))
    for scenario, box in [('primary', [0, 0, w, h]), ('guarded', [margin, margin, w-margin, h-margin])]:
        clipped = disk_nerve(xy, radii, marks, box)
        result = summary_diagrams(clipped, grid)
        expected = pd.read_csv(data / f'observed_{tag}_grain_{scenario}.csv').iloc[0]
        np.testing.assert_array_equal(result, expected)
        scale = config['scale_nm_per_px']
        np.testing.assert_array_equal(result, summary_diagrams(disk_nerve(xy*scale, radii*scale, marks, np.array(box)*scale), grid))
    h1_counts.append(len(bars[1]))
    terminal_h0.append(int(bar_count(bars[0], T, T)[0]))
    for model_index, model in enumerate(MODELS, 1):
        with np.load(ROOT / f'raw/sim_{tag}_{model}.npz') as bank:
            np.testing.assert_array_equal(bank['shared_marks'], marks)
            np.testing.assert_array_equal(bank['event_grid'], grid)
            values = bank['primary']
            assert len(values) == draws and np.all(values >= 0)
            replicate = 123
            rng = np.random.default_rng(np.random.SeedSequence([config['seed'], panel_index, model_index, replicate]))
            points, _ = simulate(model, len(cat), w, h, rng)
            ids = rng.permutation(len(cat))
            sample = disk_nerve(points, radii[ids], marks[ids])
            np.testing.assert_array_equal(summary_diagrams(sample, grid), values[replicate])
        if model == 'Matern_II':
            distances = pd.read_csv(ROOT / f'raw/sampling_{tag}_{model}.csv').min_distance_px
            assert len(distances) == draws and distances.min()+1e-8 >= .35*np.sqrt(w*h/len(cat))
    with np.load(ROOT / f'raw/sim_{tag}_Pixel_permutation.npz') as bank:
        for scenario in ('primary', 'guarded', 'coarse4'):
            assert len(bank[scenario]) == draws and np.all(bank[scenario] >= 0)
q = pd.read_csv(data / 'calibration_comparison.csv').query("statistic=='joint'")
result = dict(shared_centre_marks_all_panels=True, observed_clipped_disk_geometry_all_panels=True,
              physical_unit_rescaling_invariant=True, seed_reproduction_30_cases=True,
              matern_II_hard_core_all_draws=True, observed_H1_intervals=h1_counts,
              observed_final_H0=terminal_h0, max_observed_joint_discarded_residual=float(q.observed_nullspace_residual.max()),
              disk_replicates=30*draws, pixel_replicates=6*draws, pilot=config['pilot'],
              calibration=config['calibration'], evaluation=config['evaluation'])
result['bank_hashes'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT / 'raw').glob('sim_*.npz'))}
(ROOT / 'VALIDATION.json').write_text(json.dumps(result, indent=2)+'\n')
print('Shared marks, all bank dimensions, hard-core distances, and independent seeded examples verified.')
