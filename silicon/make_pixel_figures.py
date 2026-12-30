"""Exact illustrations from frozen 3-minute ROI; no resampling of the data."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
DATA = HERE / 'analysis' / 'data'
OUT = HERE / 'black_silicon_figures'
OUT.mkdir(exist_ok=True)
g = np.load(DATA / 'gray_3.npy')
F = np.load(DATA / 'filtration_3_pixel_primary.npy')
h, w = g.shape
q = g.reshape(h//2, 2, w//2, 2).min(axis=(1,3))
expected = 1.5 * rankdata(q.ravel(), method='max').reshape(q.shape)/q.size
assert np.array_equal(F, expected)
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 10, 'pdf.fonttype': 42})
scale = 200/23
# A fixed 16 x 16 source-pixel patch, exactly aligned with the analysis grid.
x, y, size = 88, 44, 16
patch = g[y:y+size, x:x+size]
smallq = q[y//2:(y+size)//2, x//2:(x+size)//2]
smallF = F[y//2:(y+size)//2, x//2:(x+size)//2]
contrast = patch.reshape(8,2,8,2).max(axis=(1,3))-smallq
by,bx = np.unravel_index(contrast.argmax(),contrast.shape)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), layout='constrained')
axes[0].imshow(g, cmap='gray', vmin=0, vmax=1, interpolation='nearest', extent=(0,w*scale,h*scale,0))
axes[0].add_patch(Rectangle((x*scale,y*scale),size*scale,size*scale,fill=False,ec='#db4f2b',lw=1.6))
axes[0].set(title='(a) Frozen 3-minute region', xlabel='x (nm)', ylabel='y (nm)')
axes[1].imshow(patch,cmap='gray',vmin=0,vmax=1,interpolation='nearest',extent=(0,16,16,0))
axes[1].set_xticks(np.arange(0,17,2)); axes[1].set_yticks(np.arange(0,17,2))
axes[1].grid(color='#db4f2b',lw=.7)
axes[1].add_patch(Rectangle((2*bx,2*by),2,2,fill=False,ec='#20c9ec',lw=2))
axes[1].set(title='(b) Source pixels in 2 x 2 blocks',xlabel='Source-pixel offset',ylabel='Source-pixel offset')
axes[2].imshow(smallq,cmap='gray',vmin=0,vmax=1,interpolation='nearest',extent=(0,16,16,0))
axes[2].set_xticks(np.arange(0,17,2)); axes[2].set_yticks(np.arange(0,17,2))
axes[2].grid(color='#db4f2b',lw=.7)
axes[2].add_patch(Rectangle((2*bx,2*by),2,2,fill=False,ec='#20c9ec',lw=2))
axes[2].set(title='(c) Minimum value in each block',xlabel='Source-pixel offset')
fig.savefig(OUT/'pixel_block_rule.pdf'); plt.close(fig)

fig = plt.figure(figsize=(10,5.5),layout='constrained')
gs = fig.add_gridspec(2,3)
ax = fig.add_subplot(gs[0,0])
# Numerical example is the cyan-outlined block in the displayed patch.
v=patch[2*by:2*by+2,2*bx:2*bx+2]
ax.imshow(v,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
for iy in range(2):
    for ix in range(2):
        ax.text(ix,iy,f'{v[iy,ix]:.3f}',ha='center',va='center',color='white' if v[iy,ix]<.5 else 'black',fontsize=13)
ax.set_xticks([]); ax.set_yticks([])
q0=smallq[by,bx]; count=int((q<=q0).sum()); a0=smallF[by,bx]
ax.set_title('(a) One actual 2 x 2 block')
ax.set_xlabel(f'min = {q0:.3f}; rank = {count}/{q.size}\narrival = 1.5 x rank = {a0:.4f}',fontsize=9)
ax=fig.add_subplot(gs[0,1:])
im=ax.imshow(F,cmap='viridis',vmin=0,vmax=1.5,interpolation='nearest',extent=(0,w*scale,h*scale,0))
ax.set_title('(b) Arrival marks over the entire region')
ax.set_xlabel('x (nm)'); ax.set_ylabel('y (nm)')
fig.colorbar(im,ax=ax,label='Dimensionless arrival mark',fraction=.035,pad=.02)
for j,u in enumerate([.2,.6,1.]):
    ax=fig.add_subplot(gs[1,j])
    ax.imshow(F>u,cmap='gray',vmin=0,vmax=1,interpolation='nearest',extent=(0,w*scale,h*scale,0))
    ax.set_title(f'({chr(99+j)}) Occupied cells at u = {u:g}')
    ax.set_xlabel('x (nm)')
    if j==0: ax.set_ylabel('y (nm)')
fig.savefig(OUT/'pixel_arrival_sequence.pdf'); plt.close(fig)
print(f'Verified {q.size} exact marks; example q={q0}, rank={count}, A={a0}.')
