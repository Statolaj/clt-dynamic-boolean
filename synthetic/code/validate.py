"""Cross-check fast ranks against the limit-to-colimit map of a finite H0 zigzag."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components
from simulate import vectors, locations


def echelon(words):
    basis={}
    for word in words:
        while word:
            j=word.bit_length()-1
            if j not in basis:
                basis[j]=word
                break
            word ^= basis[j]
    return basis


def rank_over_interval(xy,r,a,d,s,t):
    times=np.unique(np.r_[s,t,a[(a>s)&(a<=t)],d[(d>s)&(d<=t)]])
    adjacency=cdist(xy,xy)<=r[:,None]+r[None,:]
    slices=[]
    offsets=[0]
    for time in times:
        ids=np.flatnonzero((a<=time)&(d>time))
        n,labels=connected_components(adjacency[np.ix_(ids,ids)],directed=False)
        slices.append([set(ids[labels==j]) for j in range(n)])
        offsets.append(offsets[-1]+n)
    relations=[];equations=[]
    for k in range(len(times)-1):
        src,dst=(k+1,k) if np.any(d==times[k+1]) else (k,k+1)
        eq=[1<<(offsets[dst]+j) for j in range(len(slices[dst]))]
        for i,component in enumerate(slices[src]):
            j=next(j for j,c in enumerate(slices[dst]) if component<=c)
            source=1<<(offsets[src]+i);target=1<<(offsets[dst]+j)
            relations.append(source^target)
            eq[j]^=source
        equations.extend(eq)
    # The inverse limit consists of compatible assignments to all slices.
    pivots=echelon(equations)
    images=[]
    for free in set(range(offsets[-1]))-pivots.keys():
        v=1<<free
        for i,row in sorted(pivots.items()):
            if (v&row).bit_count()%2: v^=1<<i
        images.append(v&((1<<offsets[1])-1))
    # The colimit identifies vectors related by the inclusion maps.
    return len(echelon(relations+images))-len(echelon(relations))


if __name__=='__main__':
    total=0
    for j in range(280):
        rng=np.random.default_rng(1700+j)
        xy=rng.uniform(-3,3,(rng.integers(2,18),2))
        r=np.clip(rng.normal(1,.1,len(xy)),.5,1.5)
        a=rng.uniform(0,1.5,len(xy));d=a+rng.exponential(1,len(xy))
        reference=[rank_over_interval(xy,r,a,death,s,t)
                   for death in (np.full(len(xy),np.inf),d) for s,t in ((.2,.6),(.6,1.),(1.,1.4))]
        np.testing.assert_array_equal(vectors(xy,r,a,d),reference)
        total+=len(reference)
    print(f'{total} interval ranks agree with independent event-by-event linear algebra over F2.')
    from scipy.spatial import cKDTree
    for h in (.3,.5):
        for i in range(64):
            pts=locations(np.random.default_rng(i),25,'Matern II',h)
            assert not cKDTree(pts).query_pairs(h-1.e-12)
    print('Checked hard-core spacing for 128 synthetic Matérn II configurations.')
