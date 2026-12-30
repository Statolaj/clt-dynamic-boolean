"""Regenerate independent pixel permutations and all three pixel sensitivity banks."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from clock import pixel_arrivals
from core import columns,T
ROOT=Path(__file__).resolve().parents[1]

from pixel_observations import barcode
from core import summary_diagrams


def pixel_summary(field, grid):
    """Convert integer event indices to filtration values before computing bars."""
    if field.min() < 0 or field.max() >= len(grid):
        raise ValueError("Pixel mark outside native grid")
    values = np.asarray(grid)[field]
    return summary_diagrams([barcode(values, d) for d in (0, 1)], grid)


def task(job):
    tag,pi=job
    cfg=json.loads((ROOT/'protocol.json').read_text())
    gray=np.load(ROOT/f'data/gray_{tag}.npy');h,w=gray.shape
    coarse=gray[:h//4*4,:w//4*4].reshape(h//4,4,w//4,4).min(axis=(1,3))
    primary=pixel_arrivals(gray)
    coarse=T*rankdata(coarse,method='max').reshape(coarse.shape)/coarse.size
    g=cfg['panels'][tag]['guard_px']//2
    grids=[np.unique(np.r_[0.,f.ravel(),T]) for f in (primary,coarse)]
    a,b=[np.searchsorted(grid,f).astype(np.int32) for grid,f in zip(grids,[primary,coarse])]
    cases={'primary':(a,grids[0]),'guarded':(a[g:-g,g:-g],grids[0]),'coarse4':(b,grids[1])}
    draws=sum(cfg[k] for k in ['pilot','calibration','evaluation'])
    output={}
    for sc,(f,grid) in cases.items():
        names=columns(grid);obs=pixel_summary(f,grid)
        pd.DataFrame([obs],columns=names).to_csv(ROOT/f'data/observed_{tag}_pixel_{sc}.csv',index=False)
        pd.DataFrame({'u':grid}).to_csv(ROOT/f'data/grid_{tag}_pixel_{sc}.csv',index=False)
        output[sc]=np.empty((draws,len(names)),np.int32)
    for i in range(draws):
        rng=np.random.default_rng(np.random.SeedSequence([cfg['seed'],pi,0,i]))
        f=rng.permutation(a.ravel()).reshape(a.shape)
        fc=rng.permutation(b.ravel()).reshape(b.shape)
        output['primary'][i]=pixel_summary(f,grids[0])
        output['guarded'][i]=pixel_summary(f[g:-g,g:-g],grids[0])
        output['coarse4'][i]=pixel_summary(fc,grids[1])
    target=ROOT/f'raw/sim_{tag}_Pixel_permutation.npz'
    temp=target.with_suffix('.partial.npz')
    np.savez_compressed(temp,**output);temp.replace(target)
    print(tag,draws,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=6)
    args=ap.parse_args();cfg=json.loads((ROOT/'protocol.json').read_text())
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(task,[(tag,i) for i,tag in enumerate(cfg['panels'])]))
