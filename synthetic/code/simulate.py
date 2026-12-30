"""Synthetic Boolean study. Generate independent trials and pair the two lifetime regimes."""
import argparse
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261116
DENSE_INTENSITIES = (9.6, 10, 11)
# Keep original integer-intensity streams. The new 9.6 design uses seed key 96.
INTENSITY_KEYS = {1: 1, 9.6: 96, 10: 10, 11: 11}
WINDOWS = (10, 25, 50, 100)
SETTINGS = [('Poisson', 0.), ('Thomas', .75), ('Thomas', .4), ('Matern cluster', 1.5),
            ('Matern cluster', .8), ('Matern II', .30), ('Matern II', .50),
            ('Lattice', .55), ('Lattice', .15)]
PILOT, CALIBRATION, EVALUATION, POWER, DENSE = 512, 1999, 2000, 400, 200
PHASES = ['pilot', 'calibration', 'evaluation', 'power', 'dense']


def locations(rng, n, model, parameter, intensity=1.):
    area = (2*n)**2
    if model == 'Poisson':
        return rng.uniform(-n, n, (rng.poisson(.15*intensity*area), 2))
    if model in ('Thomas', 'Matern cluster'):
        pad = 6*parameter if model == 'Thomas' else parameter
        nparents = rng.poisson((2*(n+pad))**2/6)
        parents = rng.uniform(-n-pad, n+pad, (nparents, 2))
        offspring = np.repeat(parents, rng.poisson(6*.15, nparents), axis=0)
        if model == 'Thomas':
            offspring += rng.normal(0, parameter, offspring.shape)
        else:
            angle = rng.uniform(0, 2*np.pi, len(offspring))
            radius = parameter*np.sqrt(rng.random(len(offspring)))
            offspring += np.column_stack((np.cos(angle), np.sin(angle)))*radius[:, None]
        return offspring[(np.abs(offspring)<=n).all(axis=1)]
    if model == 'Matern II':
        area_disk = np.pi*parameter**2
        candidates = -np.log1p(-area_disk)/area_disk
        m = rng.poisson(candidates*(2*(n+parameter))**2)
        xy = rng.uniform(-n-parameter, n+parameter, (m, 2))
        priority = rng.random(m)
        # Only retained-time candidates need to be tested, but all original
        # competitors, including those outside the window, count in thinning.
        query = np.flatnonzero((rng.random(m)<.15) & (np.abs(xy)<=n).all(axis=1))
        if not len(query):
            return xy[query]
        pairs = cKDTree(xy[query]).sparse_distance_matrix(cKDTree(xy), parameter, output_type='ndarray')
        lost = priority[pairs['j']] < priority[query[pairs['i']]]
        keep = np.ones(len(query), dtype=bool)
        keep[pairs['i'][lost]] = False
        return xy[query[keep]]
    number = rng.poisson(area)
    if not number:
        return np.empty((0, 2))
    side = int(np.ceil(np.sqrt(number)))
    # Uniformly select occupied grid cells, then thin by arrival, equivalently
    # sample the arriving cells directly conditional on their binomial count.
    arrived = rng.binomial(number, .15)
    chosen = rng.choice(side**2, arrived, replace=False)
    coords = np.column_stack((chosen%side, chosen//side))+.5
    coords += rng.uniform(-.5*parameter, .5*parameter, coords.shape)
    return -n+coords*(2*n/side)


def vectors(xy, radius, arrival, death):
    """Count components meeting both endpoints in the three time windows.

    A pair is joined only if the two closed disks meet while both are alive.
    Components can meet the left and right endpoints via different particles.
    Entries 0:3 use infinite lifetimes, entries 3:6 use observed lifetimes.
    """
    n = len(xy)
    result = np.zeros(6, dtype=np.int32)
    if n == 0:
        return result
    i, j = cKDTree(xy).query_pairs(2*radius.max(), output_type='ndarray').T
    dx, dy = (xy[i] - xy[j]).T
    meet = dx*dx + dy*dy <= (radius[i]+radius[j])**2
    i, j = i[meet], j[meet]
    begin = np.maximum(arrival[i], arrival[j])
    end = np.minimum(death[i], death[j])
    for k, (s, t) in enumerate(((.2, .6), (.6, 1.), (1., 1.4))):
        for offset in (0, 3):
            use = begin <= t
            left, right = arrival <= s, arrival <= t
            if offset:
                use &= (end > s) & (end > begin)
                left &= death > s
                right &= death > t
            # Isolated vertices stay in the graph and only count if active at both ends.
            adj = csr_matrix((np.ones(use.sum(), dtype=np.int8), (i[use], j[use])),
                             shape=(n, n))
            count, labels = connected_components(adj, directed=False)
            first = np.bincount(labels[left], minlength=count) > 0
            last = np.bincount(labels[right], minlength=count) > 0
            result[k+offset] = np.count_nonzero(first & last)
    return result


def batch(job):
    n, setting, phase, intensity, first, last = job
    model, parameter = SETTINGS[setting]
    out = []
    for i in range(first, last):
        rng = np.random.default_rng(np.random.SeedSequence([SEED,n,setting,phase,INTENSITY_KEYS[intensity],i]))
        xy = locations(rng,n,model,parameter,intensity)
        a = rng.uniform(0,1.5,len(xy))
        d = a+rng.exponential(1.,len(xy))
        radius = np.clip(rng.normal(1,.1,len(xy)),.5,1.5)
        counts = vectors(xy,radius,a,d)
        out.append((n,model,parameter,PHASES[phase],intensity,i,*counts))
    return out


def jobs():
    for n in WINDOWS:
        for phase, total in enumerate((PILOT,CALIBRATION,EVALUATION)):
            for k in range(0,total,40):
                yield n,0,phase,1,k,min(k+40,total)
        for setting in range(1,len(SETTINGS)):
            for k in range(0,POWER,25):
                yield n,setting,3,1,k,min(k+25,POWER)
    for intensity in DENSE_INTENSITIES:
        for k in range(0,DENSE,20):
            yield 100,0,4,intensity,k,min(k+20,DENSE)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--dense-only', action='store_true',
                    help='Replace the high-intensity trials, keeping all other phases.')
    args=ap.parse_args()
    tasks=[j for j in jobs() if not args.dense_only or j[2]==4]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, block in enumerate(pool.map(batch,tasks,chunksize=1)):
            rows.extend(block)
            if index%100 == 0:
                print(f'{index+1}/{len(tasks)} batches complete',flush=True)
    fields=['n','model','parameter','phase','intensity','replicate','M1','M2','M3','NM1','NM2','NM3']
    frame=pd.DataFrame(rows,columns=fields)
    out=ROOT/'data'/'synthetic_trials.csv.gz'
    out.parent.mkdir(exist_ok=True)
    if args.dense_only:
        if not out.exists():
            raise FileNotFoundError('Run the full simulation first.')
        assert len(frame)==3*DENSE and frame.n.eq(100).all()
        if out.exists():
            old = pd.read_csv(out)
            frame = pd.concat([old[old.phase!='dense'], frame], ignore_index=True)
    frame.to_csv(out,index=False,compression={'method':'gzip','mtime':0})
    print(len(rows),'new paired realizations',flush=True)
