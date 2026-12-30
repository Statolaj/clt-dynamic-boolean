"""Calibrate disk and pixel tests from the regenerated simulation banks."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats
from core import MODELS
ROOT=Path(__file__).resolve().parents[1]
cfg=json.loads((ROOT/'protocol.json').read_text());P=cfg['pilot'];B=cfg['calibration'];E=cfg['evaluation']

def holm(x):
    x=np.asarray(x);ix=np.argsort(x);o=np.empty(len(x));o[ix]=np.minimum(1,np.maximum.accumulate((len(x)-np.arange(len(x)))*x[ix]));return o

def ci(k,n):
    return (0 if k==0 else stats.beta.ppf(.025,k,n-k+1),1 if k==n else stats.beta.ppf(.975,k+1,n-k))

def mc(cal,scores):
    return (1+B-np.searchsorted(np.sort(cal),scores,side='left'))/(B+1)

tests=[];curves=[];quadratic=[];power=[];qdraws=[];diagnostics=[]
for label,q in cfg['panels'].items():
    for model in MODELS+['Pixel_permutation']:
        rep='pixel' if model=='Pixel_permutation' else 'grain'
        z=np.load(ROOT/f'raw/sim_{label}_{model}.npz')
        scenarios = {'CSR': ['primary', 'guarded'], 'Pixel_permutation': ['primary', 'guarded', 'coarse4']}
        for scenario in scenarios.get(model, ['primary']):
            y=z[scenario].astype(float);assert y.shape[0]==P+B+E
            o=pd.read_csv(ROOT/f'data/observed_{label}_{rep}_{scenario}.csv').iloc[0].to_numpy(float)
            grid=pd.read_csv(ROOT/f'data/grid_{label}_{rep}_{scenario}.csv',float_precision='round_trip').u.to_numpy();k=len(grid)
            if rep=='grain':
                np.testing.assert_array_equal(z['event_grid'],grid)
                np.testing.assert_array_equal(z['shared_marks'],pd.read_csv(ROOT/f'data/particles_{label}.csv',float_precision='round_trip').arrival)
            mu=y[:P].mean(0);sd=np.maximum(1,y[:P].std(0,ddof=1))
            groups={'persistent_H0':np.arange(3),'persistent_H1':np.arange(3,6),'persistent_joint':np.arange(6),
                    'curve_H0':np.arange(12,12+k),'curve_H1':np.arange(12+k,12+2*k),'global':np.r_[np.arange(6),np.arange(12,12+2*k)]}
            for name,ix in groups.items():
                scores=np.max(abs((y[:,ix]-mu[ix])/sd[ix]),axis=1);obs=max(abs((o[ix]-mu[ix])/sd[ix]));cal=scores[P:P+B]
                exc=int(np.sum(cal>=obs));lo,hi=ci(exc,B);ep=mc(cal,scores[P+B:]);count=int(np.sum(ep<=.05))
                tests.append(dict(panel=float(label),model=model,representation=rep,scenario=scenario,statistic=name,score=obs,p_mc=(1+exc)/(1+B),exceedances=exc,mc_low=lo,mc_high=hi,size_mc=count/E))
                if rep=='grain' and scenario=='primary':
                    csr=np.load(ROOT/f'raw/sim_{label}_CSR.npz')['primary'].astype(float)
                    cm=csr[:P].mean(0);cs=np.maximum(1,csr[:P].std(0,ddof=1))
                    calcsr=np.max(abs((csr[P:P+B,ix]-cm[ix])/cs[ix]),axis=1)
                    ev=np.max(abs((y[P+B:,ix]-cm[ix])/cs[ix]),axis=1);reject=int(np.sum(mc(calcsr,ev)<=.05));pl,ph=ci(reject,E)
                    power.append(dict(panel=float(label),alternative=model,statistic=name,n=E,rejected=reject,power=reject/E,low=pl,high=ph))
            if scenario!='primary':continue
            for dim in [0,1]:
                vals=y[P:P+B,12+dim*k:12+(dim+1)*k];ob=o[12+dim*k:12+(dim+1)*k]
                for j,u in enumerate(grid):curves.append(dict(panel=float(label),model=model,dimension=dim,u=u,observed=ob[j],mean=vals[:,j].mean()))
            for group,ix in {'H0':np.arange(3),'H1':np.arange(3,6),'joint':np.arange(6)}.items():
                eig,vec=np.linalg.eigh(np.cov(y[:P,ix],rowvar=False));tol=max(1e-10,eig.max()*1e-8);use=eig>tol;r=int(use.sum());basis=vec[:,use]
                dy=y[:,ix]-mu[ix];do=o[ix]-mu[ix]
                if r:
                    transform=basis/np.sqrt(eig[use]);qs=np.sum((dy@transform)**2,axis=1);qo=float(np.sum((do@transform)**2));pg=stats.chi2.sf(qo,r);cut=stats.chi2.ppf(.95,r)
                else:qs=np.zeros(len(y));qo=0;pg=np.nan;cut=np.inf
                residual=np.linalg.norm(do-basis@(basis.T@do));cq=qs[P:P+B];eq=qs[P+B:];qtol=32*np.finfo(float).eps*max(1.,abs(qo));exc=int(np.sum(cq>=qo-qtol));pm=(exc+1)/(B+1)
                kg=int(np.sum(eq>cut));km=int(np.sum(mc(cq,eq-32*np.finfo(float).eps*np.maximum(1.,np.abs(eq)))<=.05));gl,gh=ci(kg,E);ml,mh=ci(km,E)
                qlo,qhi=ci(exc,B)
                quadratic.append(dict(exceedances=exc,mc_low=qlo,mc_high=qhi,panel=float(label),model=model,representation=rep,statistic=group,rank=r,Q_observed=qo,p_gaussian_chi2=pg,p_mc=pm,observed_nullspace_residual=residual,
                    gaussian_size=kg/E,gaussian_size_low=gl,gaussian_size_high=gh,mc_size=km/E,mc_size_low=ml,mc_size_high=mh))
                qdraws.append(pd.DataFrame({'panel':float(label),'model':model,'statistic':group,'replicate':np.arange(len(y)),'Q':qs}))
            for j in range(6):
                x=y[P+B:,j];ss=x.std(ddof=1)
                diagnostics.append(dict(panel=float(label),model=model,coordinate=j,mean=x.mean(),sd=ss,zero_fraction=np.mean(x==0),skew=stats.skew(x,bias=False) if ss else np.nan,excess_kurtosis=stats.kurtosis(x,bias=False) if ss else np.nan))
df=pd.DataFrame(tests)
for name,mask in [('holm_CSR_six',(df.model=='CSR')&(df.scenario=='primary')&(df.statistic=='global')),
                  ('holm_grain_30',(df.representation=='grain')&(df.scenario=='primary')&(df.statistic=='global')),
                  ('holm_pixel_six',(df.model=='Pixel_permutation')&(df.scenario=='primary')&(df.statistic=='global'))]:df.loc[mask,name]=holm(df.loc[mask,'p_mc'])
df.to_csv(ROOT/'data/model_tests.csv',index=False)
qq=pd.DataFrame(quadratic)
for model in ['CSR','Pixel_permutation']:
    for group in ['H0','H1','joint']:
        mask=(qq.model==model)&(qq.statistic==group);qq.loc[mask,'p_mc_holm_six']=holm(qq.loc[mask,'p_mc'])
qq.to_csv(ROOT/'data/calibration_comparison.csv',index=False)
pd.DataFrame(curves).to_csv(ROOT/'data/curve_means.csv',index=False)
pd.DataFrame(power).to_csv(ROOT/'data/power.csv',index=False)
pd.DataFrame(diagnostics).to_csv(ROOT/'data/gaussian_diagnostics.csv',index=False)
pd.concat(qdraws).to_csv(ROOT/'raw/quadratic_scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
print(df[(df.scenario=='primary')&(df.statistic=='global')][['panel','model','p_mc','holm_CSR_six','holm_grain_30']].to_string(index=False))
print(qq[(qq.statistic=='joint')&qq.model.isin(['CSR','Pixel_permutation'])].to_string(index=False))
