"""Independent-pilot quadratic tests, Gaussian diagnostics, and figures."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from simulate import WINDOWS,SETTINGS,PILOT,CALIBRATION,EVALUATION,POWER,DENSE

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data'
FIG = ROOT/'figures'
DIRECTIONS = np.array([[1,0,0],[0,1,0],[0,0,1],[1,1,1],[1,-1,0],[1,0,-1]])
PROJECTIONS = ['Y1','Y2','Y3','sum','Y1-Y2','Y1-Y3']
REGIMES = [('M','Monotone'),('NM','Non-monotone')]
COLORS = ['#b8312f','#854593','#167c71','#ad5f12']


def projection(pilot):
    mu = pilot.mean(0)
    eigen, basis = np.linalg.eigh(np.cov(pilot, rowvar=False))
    keep = eigen > max(1.e-10, 1.e-8*eigen.max())
    return mu, basis[:,keep]/np.sqrt(eigen[keep]), int(keep.sum())


def score(values, mu, transform):
    return np.sum(((values-mu)@transform)**2,axis=1)


def interval(count, total):
    return stats.binomtest(count,total).proportion_ci(.95,method='exact')


def ks_distance(values):
    if np.std(values,ddof=1)==0: return np.nan
    z = np.sort((values-values.mean())/values.std(ddof=1))
    f = stats.norm.cdf(z)
    i = np.arange(len(z))
    return max(max((i+1)/len(z)-f),max(f-i/len(z)))


def analyze():
    data = pd.read_csv(DATA/'synthetic_trials.csv.gz')
    assert not data.duplicated(['n','model','parameter','phase','intensity','replicate']).any()
    tests,variances,diags,dense = [],[],[],[]
    qq={}
    for prefix,name in REGIMES:
        cols=[f'{prefix}{j}' for j in (1,2,3)]
        for n in WINDOWS:
            design = data[(data.n==n)&(data.intensity==1)]
            pilot,cal,ev = [design.loc[design.phase==phase,cols].to_numpy()
                            for phase in ('pilot','calibration','evaluation')]
            assert [len(pilot),len(cal),len(ev)]==[PILOT,CALIBRATION,EVALUATION]
            mu, transform, rank = projection(pilot)
            ref = np.sort(score(cal,mu,transform))
            crit = stats.chi2.ppf(.95,rank)
            evalq = score(ev,mu,transform)
            qq[(prefix,n)]=(rank,evalq)
            for (model,param),g in design[design.phase.isin(('power','evaluation'))].groupby(['model','parameter']):
                values=g[cols].to_numpy()
                assert len(values)==(EVALUATION if model=='Poisson' else POWER)
                q=score(values,mu,transform)
                tol=32*np.finfo(float).eps*np.maximum(1.,np.abs(q))
                mc=(1+len(ref)-np.searchsorted(ref,q-tol,side='left'))/(len(ref)+1)
                for method,reject in [('Gaussian',q>crit),('MC',mc<=.05)]:
                    k=int(reject.sum());ci=interval(k,len(q))
                    tests.append((name,n,model,param,method,rank,k,len(q),k/len(q),ci.low,ci.high))
            for label,values in zip(PROJECTIONS,(ev@DIRECTIONS.T).T):
                diags.append((name,n,label,values.mean(),values.std(ddof=1),ks_distance(values)))
            cv=np.cov(ev,rowvar=False)/(2*n)**2
            variances.append((name,n,*np.diag(cv)))
        for lam,g in data[data.phase=='dense'].groupby('intensity'):
            v=g[cols].to_numpy()
            assert len(v)==DENSE
            for j in range(3):
                y=v[:,j]
                dense.append((name,lam,j+1,y.mean(),np.median(y),y.std(ddof=1),np.mean(y<=1),ks_distance(y)))
    tests=pd.DataFrame(tests,columns=['regime','n','model','parameter','calibration','rank','reject','trials','rate','ci_low','ci_high'])
    tests.to_csv(DATA/'rejections.csv',index=False)
    pd.DataFrame(variances,columns=['regime','n','var1_per_area','var2_per_area','var3_per_area']).to_csv(DATA/'variance.csv',index=False)
    pd.DataFrame(diags,columns=['regime','n','projection','mean','sd','ks_to_fitted_normal']).to_csv(DATA/'coordinate_diagnostics.csv',index=False)
    pd.DataFrame(dense,columns=['regime','intensity','coordinate','mean','median','sd','fraction_at_most_one','ks_to_fitted_normal']).to_csv(DATA/'dense.csv',index=False)
    return tests,qq


def figures(tests,qq):
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(7.4,2.55),layout='constrained',sharex=True,sharey=True)
    probs=np.r_[np.linspace(.01,.9,50),np.arange(.91,1,.005)]
    for ax,(prefix,name) in zip(axes,REGIMES):
        for n,c,marker in [(10,'#923d32','o'),(100,'#205667','s')]:
            rank,q=qq[prefix,n]
            x=stats.chi2.ppf(probs,rank);y=np.quantile(q,probs)
            ax.plot(x,y,label=f'$n={n}$',color=c,marker=marker,ms=2,markevery=5,lw=1.2)
            ax.scatter(stats.chi2.ppf(.95,rank),np.quantile(q,.95),facecolors='none',edgecolors=c,s=38,zorder=3)
        upper=max(14.,ax.get_ylim()[1]);ax.plot([0,upper],[0,upper],ls='--',lw=.8,color='.45',zorder=0)
        ax.set_title(name);ax.set_xlabel(r'$\chi^2_3$ quantile');ax.set_xlim(0,13);ax.grid(alpha=.18)
    axes[0].set_ylabel('Simulated $Q$ quantile');axes[0].legend(frameon=False)
    fig.savefig(FIG/'null_quantiles.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(7.75,2.85),layout='constrained',sharey=True)
    for ax,(_,name) in zip(axes,REGIMES):
        for (model,param),color,label,marker in zip(SETTINGS[2::2],COLORS,['Thomas','Matérn cluster','Matérn II','Lattice'],['o','s','D','^']):
            g=tests[(tests.regime==name)&(tests.model==model)&(tests.parameter==param)&(tests.calibration=='MC')].sort_values('n')
            ax.plot(g.n,g.rate,lw=1.3,label=label,color=color,marker=marker,ms=4)
        ax.axhline(.05,color='.45',ls=':',lw=1)
        ax.set(xticks=WINDOWS,ylim=(-.035,1.045),xlabel='$n$',title=name);ax.grid(alpha=.17)
    axes[0].set_ylabel('Rejection probability')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncols=4,frameon=False)
    fig.savefig(FIG/'power_by_model.pdf');plt.close(fig)


if __name__=='__main__':
    tests,qq=analyze()
    figures(tests,qq)
    print(tests.query("model=='Poisson'").pivot(index='n',columns=['regime','calibration'],values='rate'))
    print(tests.query("n==100 and calibration=='MC'").pivot(index=['model','parameter'],columns='regime',values='rate'))
    print(pd.read_csv(DATA/'dense.csv').query('coordinate==3'))
