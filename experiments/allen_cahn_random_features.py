"""Random-feature PINN experiment on a manufactured stationary Allen-Cahn ODE/PDE."""
from pathlib import Path
import sys
import csv,json
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import rankdata,wilcoxon

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results'; NU=.05; HIDDEN=12; RIDGE=1e-5
def basis(x,w,b):
 z=x[:,None]*w[None,:]+b; t=np.tanh(z); s=1-t*t
 return np.column_stack((np.ones(len(x)),t)),np.column_stack((np.zeros(len(x)),s*w)),np.column_stack((np.zeros(len(x)),-2*t*s*w*w))
def estimate(x,u,res,bc,h):
 n=len(x)-1; diag=2*NU/h**2+3*u[1:-1]**2-1; off=np.full(n-2,-NU/h**2)
 L=np.diag(diag)+np.diag(off,1)+np.diag(off,-1); rhs=-res[1:-1].copy(); rhs[0]-=off[0]*bc[0]; rhs[-1]-=off[-1]*bc[1]
 return np.r_[bc[0],np.linalg.solve(L,rhs),bc[1]],float(np.linalg.cond(L))
def main():
 seed_start=int(sys.argv[1]) if len(sys.argv)>1 else 400
 tx=(np.arange(120)+.5)/120; x=np.linspace(0,1,401); h=x[1]-x[0]
 exact=lambda z:np.sin(np.pi*z)
 forcing=lambda z:NU*np.pi**2*np.sin(np.pi*z)+np.sin(np.pi*z)**3-np.sin(np.pi*z)
 ft=forcing(tx); fe=forcing(x); target=exact(x); penalties=(.1,1.,10.); rows=[]
 for seed in range(seed_start,seed_start+30):
  rng=np.random.default_rng(seed); w=rng.uniform(-3,3,HIDDEN); b=rng.uniform(-1,1,HIDDEN)
  phi,d1,d2=basis(tx,w,b); bp,_,_=basis(np.array([0.,1.]),w,b); pe,_,d2e=basis(x,w,b)
  for penalty in penalties:
   rp=np.sqrt(penalty)
   def fun(c):
    u=phi@c; return np.r_[-NU*(d2@c)+u**3-u-ft,rp*(bp@c),np.sqrt(RIDGE)*c]
   def jac(c):
    u=phi@c; return np.vstack((-NU*d2+(3*u*u-1)[:,None]*phi,rp*bp,np.sqrt(RIDGE)*np.eye(len(c))))
   opt=least_squares(fun,np.zeros(HIDDEN+1),jac=jac,max_nfev=1500,xtol=1e-8,ftol=1e-8,gtol=1e-4)
   u=pe@opt.x; uxx=d2e@opt.x; res=-NU*uxx+u**3-u-fe; bc=(-float(u[0]),-float(u[-1])); e=np.abs(target-u)
   est,cond=estimate(x,u,res,bc,h); est0,_=estimate(x,u,res,(0.,0.),h)
   for method,score in [('raw_residual',np.abs(res)),('linearized_residual_only',np.abs(est0)),('linearized_boundary_aware',np.abs(est))]:
    q=score[1:-1]; t=e[1:-1]; k=max(1,int(np.ceil(.1*len(t)))); rho=float(np.corrcoef(rankdata(q),rankdata(t))[0,1]); rec=float(len(set(np.argpartition(q,-k)[-k:])&set(np.argpartition(t,-k)[-k:]))/k); ratio=float(np.linalg.norm(score)/max(np.linalg.norm(e),1e-12));
    rows.append({'seed':seed,'bc_penalty':penalty,'method':method,'converged':int(opt.success),'nfev':opt.nfev,'training_residual_rms':float(np.sqrt(np.mean(fun(opt.x)[:len(tx)]**2))),'solution_rel_l2':float(np.linalg.norm(target-u)/np.linalg.norm(target)),'boundary_mismatch_l2':float(np.linalg.norm(bc)),'linearized_operator_cond':cond,'estimate_to_true_error_norm_ratio':ratio,'false_reassurance':int(np.linalg.norm(target-u)/np.linalg.norm(target)>.05 and ratio<.5),'spearman':rho,'top10_recall':rec,'map_mae':float(np.mean(np.abs(score-e)))})
 OUT.mkdir(exist_ok=True)
 stem='allen_cahn_random_features' if seed_start==400 else f'allen_cahn_random_features_seed{seed_start}'
 with (OUT/f'{stem}.csv').open('w',newline='',encoding='utf-8') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
 summary={'design':{'equation':'-0.05 u_xx + u^3 - u = f','exact_solution':'sin(pi*x)','seed_range':f'{seed_start}-{seed_start+29}','features':HIDDEN,'collocation_points':len(tx),'evaluation_points':len(x),'boundary_penalties':penalties,'optimizer':'SciPy least_squares; max_nfev=1500; xtol=ftol=1e-8; gtol=1e-4','architecture':'fixed random tanh features with fitted output coefficients','scope':'new nonlinear operator; 1-D manufactured stationary Allen-Cahn problem'},'groups':{}}
 for p in penalties:
  g={}; summary['groups'][str(p)]=g
  for method in ('raw_residual','linearized_residual_only','linearized_boundary_aware'):
   z=[r for r in rows if r['bc_penalty']==p and r['method']==method]; g[method]={m:{'mean':float(np.mean([r[m] for r in z])),'sd':float(np.std([r[m] for r in z],ddof=1))} for m in ('solution_rel_l2','training_residual_rms','boundary_mismatch_l2','linearized_operator_cond','estimate_to_true_error_norm_ratio','spearman','top10_recall','map_mae')}; g[method]['convergence_rate']=float(np.mean([r['converged'] for r in z])); g[method]['false_reassurance_rate']=float(np.mean([r['false_reassurance'] for r in z]))
  a=np.array([r['spearman'] for r in rows if r['bc_penalty']==p and r['method']=='linearized_boundary_aware']); b=np.array([r['spearman'] for r in rows if r['bc_penalty']==p and r['method']=='linearized_residual_only']); d=a-b; test=wilcoxon(a,b,alternative='greater',method='auto'); brng=np.random.default_rng(611+p.__int__()); boot=np.mean(brng.choice(d,size=(10000,len(d)),replace=True),axis=1); g['paired_test']={'wilcoxon_stat':float(test.statistic),'p_one_sided':float(test.pvalue),'mean_delta':float(d.mean()),'bootstrap_95_ci':[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))],'n':len(a)}
 (OUT/f'{stem}.json').write_text(json.dumps(summary,indent=2),encoding='utf-8'); print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
