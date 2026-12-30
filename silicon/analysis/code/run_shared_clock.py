"""Recompute all disk barcodes and test coordinates on the shared image clock."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from core import MODELS, T, columns, summary_diagrams
from disk_backend import disk_nerve
from clock import centre_marks
ROOT=Path(__file__).resolve().parents[1]

def run(job):
    cache,label,model=job
    cfg=json.loads((ROOT/'protocol.json').read_text())
    q=cfg['panels'][label]
    p=pd.read_csv(ROOT/f'data/particles_{label}.csv',float_precision='round_trip')
    xy=p[['x_px','y_px']].to_numpy()
    radii=p.raw_radius_px.to_numpy()
    marks=p.arrival.to_numpy()
    image = ROOT / f"data/gray_{label}.npy"
    if image.exists():
        np.testing.assert_array_equal(centre_marks(np.load(image), xy), marks)
    grid=np.unique(np.r_[0.,marks,T]); names=columns(grid)
    phase=np.repeat(['pilot','calibration','evaluation'],[cfg[k] for k in ['pilot','calibration','evaluation']])
    scenarios={'primary':None}
    if model=='CSR':
        g=q['guard_px']
        scenarios['guarded']=[g,g,q['width']-g,q['height']-g]
        for sc,box in scenarios.items():
            bars=disk_nerve(xy,radii,marks,box)
            obs=summary_diagrams(bars,grid)
            pd.DataFrame([obs],columns=names).to_csv(ROOT/f'data/observed_{label}_grain_{sc}.csv',index=False)
            pd.DataFrame({'u':grid}).to_csv(ROOT/f'data/grid_{label}_grain_{sc}.csv',index=False)
            pairs=[(dim,b,d) for dim,diagram in enumerate(bars) for b,d in diagram]
            pd.DataFrame(pairs,columns=['dimension','birth','death']).to_csv(ROOT/f'data/diagram_{label}_grain_{sc}.csv',index=False)
    with np.load(cache/f'centres_{label}_{model}.npz') as z:
        points=z['points'];order=z['permutation']
        if len(points)!=len(phase):
            raise ValueError("The centre cache has an incorrect number of draws")
        sampling=pd.DataFrame({'replicate':np.arange(len(phase)),'attempts':z['attempts'],'min_distance_px':z['min_distance']})
    banks={}
    for sc,box in scenarios.items():
        out=np.empty((len(points),len(names)),dtype=np.int32)
        for i,(pts,ix) in enumerate(zip(points,order)):
            bars=disk_nerve(pts,radii[ix],marks[ix],box)
            out[i]=summary_diagrams(bars,grid)
        banks[sc]=out
        frame=pd.DataFrame(out,columns=names)
        frame.insert(0,'replicate',np.arange(len(phase)));frame.insert(1,'phase',phase)
        frame.to_csv(ROOT/f'raw/statistics_{label}_{model}_{sc}.csv.gz',index=False,compression={'method':'gzip','compresslevel':4,'mtime':0})
    sampling.to_csv(ROOT/f'raw/sampling_{label}_{model}.csv',index=False)
    target=ROOT/f'raw/sim_{label}_{model}.npz'
    temporary=target.with_suffix('.partial.npz')
    np.savez_compressed(temporary,**banks,shared_marks=marks,event_grid=grid)
    temporary.replace(target)
    print(f'{label} {model}: {len(points)} {list(scenarios)}',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    cfg=json.loads((ROOT/'protocol.json').read_text())
    jobs=[(args.cache,label,model) for label in cfg['panels'] for model in MODELS]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        list(executor.map(run,jobs,chunksize=1))
