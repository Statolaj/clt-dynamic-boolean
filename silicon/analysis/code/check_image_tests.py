"""Recalculate main-text image p-values from the regenerated independent MC banks."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2

root=Path(__file__).resolve().parents[1]
data=root/'data'
dg=pd.read_csv(data/'model_tests.csv').query("scenario=='primary' and statistic=='global'").set_index(['panel','model'])
qq=pd.read_csv(data/'calibration_comparison.csv').query("statistic=='joint'").set_index(['panel','model'])
p,b=512,9999
rows=[]
for (duration,model),ref in dg.iterrows():
    rep=ref.representation
    full=np.load(root/f'raw/sim_{duration:g}_{model}.npz')['primary']
    obs=pd.read_csv(data/f'observed_{duration:g}_{rep}_primary.csv').iloc[0].to_numpy(float)
    mu=full[:p].mean(axis=0)
    sd=np.maximum(1.,full[:p].std(axis=0,ddof=1))
    cols=np.r_[0:6,12:len(obs)]
    observed=max(abs((obs[cols]-mu[cols])/sd[cols]))
    sims=full[p:p+b,cols]
    sim_score=np.max(abs((sims-mu[cols])/sd[cols]),axis=1)
    d_p=(1+np.sum(sim_score>=observed))/(b+1)
    assert d_p==ref.p_mc
    # Same projection and array shapes as in the analysis, including ties.
    ix=np.arange(6)
    y=full.astype(float)
    eig,vec=np.linalg.eigh(np.cov(y[:p,ix],rowvar=False))
    keep=eig>max(1e-10,1e-8*eig.max())
    transform=vec[:,keep]/np.sqrt(eig[keep])
    q_obs=np.sum(((obs[:6]-mu[:6])@transform)**2)
    q_all=np.sum(((y[:,ix]-mu[ix])@transform)**2,axis=1)
    q_sims=q_all[p:p+b]
    g_p=chi2.sf(q_obs,keep.sum())
    prev=qq.loc[(duration,model)]
    # Count numerically indistinguishable Q values as ties (same discrete vector
    # can otherwise differ by a few ulps in matrix-vector vs matrix-matrix products).
    q_tol=32*np.finfo(float).eps*max(1.,abs(q_obs))
    q_p=(1+np.sum(q_sims>=q_obs-q_tol))/(b+1)
    assert q_p == prev.p_mc
    np.testing.assert_allclose(g_p,prev.p_gaussian_chi2,rtol=1e-10,atol=0)
    # Apply the same numerical tie convention to the independent size study.
    eq=q_all[p+b:]
    eps=32*np.finfo(float).eps*np.maximum(1.,np.abs(eq))
    eval_p=(1+b-np.searchsorted(np.sort(q_sims),eq-eps,side='left'))/(b+1)
    size=float(np.mean(eval_p<=.05))
    assert size == prev.mc_size
    rows.append([duration,model,d_p,q_p,g_p,int(keep.sum()),size])
pd.DataFrame(rows,columns=['etch_min','reference','p_MC_D','p_MC_Q','p_G_Q','covariance_rank','size_MC_Q']).to_csv(
    data/'image_pvalues.csv',index=False)
print(f'Checked all {len(rows)} global MC, joint MC and joint Gaussian comparisons.')
