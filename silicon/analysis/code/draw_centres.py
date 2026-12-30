"""Replay the original simulation streams. Store centre configurations in a transient cache."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.spatial import cKDTree
from core import MODELS, simulate

ROOT = Path(__file__).resolve().parents[1]

def draw_job(job):
    cache, duration, model_index, panel_index = job
    model = MODELS[model_index-1]
    config = json.loads((ROOT/'protocol.json').read_text())
    settings = config['panels'][duration]
    count = settings['n']
    draws = sum(config[k] for k in ['pilot', 'calibration','evaluation'])
    target = cache/f'centres_{duration}_{model}.npz'
    xy = np.empty((draws,count,2),dtype=np.float64)
    permutation = np.empty((draws,count),dtype=np.int16)
    attempts = np.empty(draws,dtype=np.int32)
    distances = np.empty(draws)
    for i in range(draws):
        seed = np.random.SeedSequence([config['seed'],panel_index,model_index,i])
        rng = np.random.default_rng(seed)
        pts, attempts[i] = simulate(model,count,settings['width'],settings['height'],rng)
        xy[i] = pts
        permutation[i] = rng.permutation(count)
        distances[i] = cKDTree(pts).query(pts,k=2)[0][:,1].min()
    temporary = target.with_suffix('.partial.npz')
    np.savez(temporary,points=xy,permutation=permutation,attempts=attempts,min_distance=distances)
    temporary.replace(target)
    print(f'{duration} {model} {draws}',flush=True)

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=6)
    options = parser.parse_args()
    options.cache.mkdir(exist_ok=True,parents=True)
    config = json.loads((ROOT/'protocol.json').read_text())
    jobs=[(options.cache,lab,mi,pi) for pi,lab in enumerate(config['panels'])
          for mi in range(1,len(MODELS)+1)]
    with ProcessPoolExecutor(max_workers=options.workers) as ex:
        list(ex.map(draw_job,jobs,chunksize=1))
