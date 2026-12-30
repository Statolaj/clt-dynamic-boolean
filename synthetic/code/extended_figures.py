"""Restore the histograms, Normal Q-Q plots and two-setting power figures from the current trials."""
from pathlib import Path
import numpy as np
from simulate import DENSE_INTENSITIES
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'figures'
BLUE = '#325e81'
RED = '#ad412d'
GREY = '#646667'
plt.rcParams.update({'font.size':8.5, 'axes.spines.top':False, 'axes.spines.right':False,
                     'pdf.fonttype':42,'axes.linewidth':.57, 'xtick.major.width':.55,
                     'ytick.major.width':.55})


def draw_distribution(ax, values, integer_bins=False):
    n = len(values)
    sd = np.std(values, ddof=1)
    if sd == 0:
        for panel in ax:
            panel.set_xticks([])
            panel.set_yticks([])
            for spine in panel.spines.values():
                spine.set_visible(False)
            panel.text(.5,.5, f'All values\nequal {values[0]:g}' if panel is ax[0] else 'Zero sample\nvariance',
                       transform=panel.transAxes, ha='center', va='center', fontsize=7.6, color=GREY)
        return
    z = (values - np.mean(values))/sd
    # With sparse integer support, put each observed integer at its bin centre.
    # With larger counts use 24 equal-width bins. Both choices include all observations.
    if integer_bins or np.ptp(values) <= 20:
        edges = (np.arange(values.min()-.5, values.max()+1.5)-values.mean())/sd
    else:
        edges = np.histogram_bin_edges(z, bins=24)
    hist, qq = ax
    hist.hist(z, bins=edges, density=True, color=BLUE, edgecolor='none' if integer_bins else 'white', linewidth=.20, rwidth=.94 if integer_bins else 1.0)
    x = np.linspace(min(-3.3,min(edges)), max(3.3,max(edges)), 140)
    hist.plot(x, stats.norm.pdf(x), color=RED, lw=1.)
    prob = (np.arange(n)+.5)/n
    xq = stats.norm.ppf(prob)
    qq.scatter(xq,np.sort(z),s=2.5,color=BLUE,lw=0)
    qq.plot([xq[0],xq[-1]],[xq[0],xq[-1]],color=RED,lw=.85)
    for a in ax:
        a.tick_params(labelsize=7.2, length=2, pad=1.5)
        a.xaxis.set_major_locator(MaxNLocator(nbins=3,integer=True))
        a.yaxis.set_major_locator(MaxNLocator(nbins=3))
        a.margins(x=.04)


def diagnostic_figure(data, row_key, row_values, projections, labels, name, height, prefix='NM'):
    # Each column pair compares the density (left) and ordered quantiles (right).
    fig, axes = plt.subplots(len(row_values),2*len(projections),
                             figsize=(8.1,height),squeeze=False)
    if row_key == 'intensity':
        fig.subplots_adjust(left=.07,right=.992,top=.885,bottom=.065,wspace=.59,hspace=.48)
    else:
        fig.subplots_adjust(left=.08,right=.993,top=.89,bottom=.08,wspace=.61,hspace=.57)
    for i, value in enumerate(row_values):
        group=data[data[row_key]==value]
        y=group[[f'{prefix}{k}' for k in (1,2,3)]].to_numpy()
        expected = 2000 if row_key=='n' else 200
        assert len(y)==expected
        for j, projection in enumerate(projections):
            pair=axes[i,2*j:2*j+2]
            draw_distribution(pair, y@projection, integer_bins=(row_key=="intensity"))
            if i==0:
                for axis,title in zip(pair,['Hist.','Q–Q']):
                    axis.set_title(title,fontsize=7.7,pad=1.8,color=GREY)
                p=pair[0].get_position(); q=pair[1].get_position()
                fig.text((p.x0+q.x1)/2,.967,labels[j],ha='center',va='center',fontsize=10)
        pos=axes[i,0].get_position()
        rowname = '$n=%d$'%value if row_key=='n' else r'$\lambda=%g$'%value
        fig.text(.009,(pos.y0+pos.y1)/2,rowname,ha='left',va='center',rotation=90,fontsize=9)
    fig.savefig(OUT/name,bbox_inches='tight',pad_inches=.025)
    plt.close(fig)


def power_figure(rates,regime,name):
    families=[('Thomas','Thomas',r'\sigma'),('Matern cluster','Matérn cluster','R_c'),
              ('Matern II','Matérn II','h'),('Lattice','Perturbed lattice','j')]
    fig,axes=plt.subplots(2,2,figsize=(7.25,2.95),sharex=True,sharey=True)
    fig.subplots_adjust(left=.095,right=.988,top=.91,bottom=.15,wspace=.16,hspace=.50)
    for ax,(model,title,symbol) in zip(axes.flat,families):
        group=rates[(rates.model==model)&(rates.regime==regime)&(rates.calibration=='MC')]
        assert len(group)==8
        colors=[RED,BLUE] if model=='Thomas' else [BLUE,RED]
        for (param,part),color,marker in zip(group.groupby('parameter',sort=True),colors,['o','s']):
            part=part.sort_values('n')
            ax.plot(part.n,part.rate,marker=marker,ms=3,lw=1.35,color=color,
                    label=f'${symbol}={param:.2f}$')
        ax.axhline(.05,ls=':',color=GREY,lw=.85)
        ax.set(ylim=(-.03,1.05),xticks=[10,25,50,100],yticks=[0,.5,1])
        ax.set_title(title,fontsize=9,pad=2)
        ax.legend(loc='center left',frameon=False,fontsize=7.6,handlelength=1.4,
                  bbox_to_anchor=(.005,.57),labelspacing=.1)
        ax.tick_params(length=2.5,pad=2)
    fig.supylabel('Rejection probability',x=.005,fontsize=9)
    fig.supxlabel('Window parameter $n$',y=.002,fontsize=9)
    fig.savefig(OUT/name,bbox_inches='tight',pad_inches=.03)
    plt.close(fig)


def dense_figures(draws):
    dense = draws.query("phase=='dense' and n==100")
    for prefix, regime in [('NM','nonmonotone'), ('M','monotone')]:
        diagnostic_figure(dense,'intensity', DENSE_INTENSITIES,
                          [[1,0,0],[0,1,0],[0,0,1],[1,1,1]],
                          ['$Y_1$','$Y_2$','$Y_3$','$Y_1+Y_2+Y_3$'],
                          f'dense_{regime}.pdf',3.9,prefix)


if __name__=='__main__':
    draws=pd.read_csv(ROOT/'data/synthetic_trials.csv.gz')
    rates=pd.read_csv(ROOT/'data/rejections.csv')
    diagnostic_figure(draws.query("phase=='evaluation' and model=='Poisson'"),'n',
                      [10,25,50,100],[[1,1,1],[1,-1,0],[1,0,-1]],
                      ['$Y_1+Y_2+Y_3$','$Y_1-Y_2$','$Y_1-Y_3$'],'finite_projections.pdf',4.15)
    dense_figures(draws)
    power_figure(rates,'Non-monotone','power_nonmonotone.pdf')
    power_figure(rates,'Monotone','power_monotone.pdf')
