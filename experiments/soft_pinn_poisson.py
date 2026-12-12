"""Soft-BC Poisson experiment using a fixed random-feature PINN and SciPy."""
from __future__ import annotations
import csv, json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata, wilcoxon

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'

def corr(a,b): return float(np.corrcoef(rankdata(a),rankdata(b))[0,1])
def recall10(score,truth):
    k=max(1,int(np.ceil(.1*len(truth))))
    return len(set(np.argpartition(score,-k)[-k:].tolist()) & set(np.argpartition(truth,-k)[-k:].tolist()))/k
def basis(x,w,b):
    z=x[:,None]*w[None,:]+b[None,:]; t=np.tanh(z)
    phi=np.column_stack((np.ones(len(x)),t)); d2=np.column_stack((np.zeros(len(x)),-2*w[None,:]**2*t*(1-t*t)))
    return phi,d2
def defect(resid,bc,h):
    n=len(resid)-1
    A=np.diag(np.full(n-1,2.))+np.diag(np.full(n-2,-1.),1)+np.diag(np.full(n-2,-1.),-1)
    rhs=-resid[1:-1]*h*h; rhs[0]+=bc[0]; rhs[-1]+=bc[1]
    return np.r_[bc[0],np.linalg.solve(A,rhs),bc[1]]
def main():
    tx=(np.arange(80)+.5)/80; x=np.linspace(0,1,401); h=x[1]-x[0]
    exact=lambda z: np.sin(np.pi*z)+.35*np.sin(3*np.pi*z)
    f=np.pi**2*np.sin(np.pi*tx)+.35*9*np.pi**2*np.sin(3*np.pi*tx)
    fe=np.pi**2*np.sin(np.pi*x)+.35*9*np.pi**2*np.sin(3*np.pi*x); exact_eval=exact(x)
    records=[]; penalties=(.1,1.,10.); hidden=8
    for seed in range(30):
        rng=np.random.default_rng(seed); w=rng.uniform(-4,4,hidden); b=rng.uniform(-1,1,hidden)
        phi,d2=basis(tx,w,b); bcphi,_=basis(np.array([0.,1.]),w,b)
        pe, d2e=basis(x,w,b)
        for penalty in penalties:
            design=np.vstack((-d2,np.sqrt(penalty)*bcphi)); target=np.r_[f,0.,0.]
            coef,*_=np.linalg.lstsq(design,target,rcond=None)
            pred=pe@coef; residual=-d2e@coef-fe; bc=(-float(pred[0]),-float(pred[-1]))
            truth=np.abs(exact_eval-pred); methods={'raw_residual':np.abs(residual),'residual_only_defect':np.abs(defect(residual,(0.,0.),h)),'boundary_aware_defect':np.abs(defect(residual,bc,h))}
            for name,score in methods.items():
                records.append({'seed':seed,'bc_penalty':penalty,'method':name,'solution_rel_l2':float(np.linalg.norm(pred-exact_eval)/np.linalg.norm(exact_eval)),'boundary_mismatch_l2':float(np.linalg.norm(bc)),'spearman':corr(score[1:-1],truth[1:-1]),'top10_recall':recall10(score[1:-1],truth[1:-1]),'error_map_mae':float(np.mean(np.abs(score-truth)))})
    OUT.mkdir(exist_ok=True)
    with (OUT/'soft_pinn_poisson.csv').open('w',newline='',encoding='utf-8') as fcsv:
        wr=csv.DictWriter(fcsv,fieldnames=list(records[0])); wr.writeheader(); wr.writerows(records)
    summary={'design':{'seeds':30,'hidden_features':hidden,'collocation_points':len(tx),'evaluation_points':len(x),'boundary_penalties':penalties,'solution':'sin(pi x)+0.35 sin(3 pi x)','training':'least-squares residual minimization in a fixed random tanh feature network','scope':'soft-BC linear Poisson; random-feature PINN, not fully trained deep PINN'},'groups':{}}
    for p in penalties:
        g={}; summary['groups'][str(p)]=g
        for method in ('raw_residual','residual_only_defect','boundary_aware_defect'):
            rr=[r for r in records if r['bc_penalty']==p and r['method']==method]
            g[method]={m:{'mean':float(np.mean([r[m] for r in rr])),'sd':float(np.std([r[m] for r in rr],ddof=1))} for m in ('solution_rel_l2','boundary_mismatch_l2','spearman','top10_recall','error_map_mae')}
        a=[r['spearman'] for r in records if r['bc_penalty']==p and r['method']=='boundary_aware_defect']; b=[r['spearman'] for r in records if r['bc_penalty']==p and r['method']=='residual_only_defect']
        test=wilcoxon(a,b,alternative='greater',method='auto'); g['paired_wilcoxon_boundary_vs_residual_only']={'statistic':float(test.statistic),'p_value':float(test.pvalue),'n':len(a)}
    (OUT/'soft_pinn_poisson.json').write_text(json.dumps(summary,indent=2),encoding='utf-8'); print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
