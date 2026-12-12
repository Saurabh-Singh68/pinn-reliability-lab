"""Random-feature PINN on a multi-frequency nonlinear manufactured solution."""
from pathlib import Path
import csv,json
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import rankdata,wilcoxon

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results'; NU=.1; RIDGE=1e-5; HIDDEN=10
def basis(x,w,b):
 z=x[:,None]*w[None,:]+b; t=np.tanh(z); s=1-t*t
 return np.column_stack((np.ones(len(x)),t)),np.column_stack((np.zeros(len(x)),s*w)),np.column_stack((np.zeros(len(x)),-2*t*s*w*w))
def defect(x,u,ux,res,bc,h):
 n=len(x)-1; lo=-NU/h**2-u[1:-1]/(2*h); di=2*NU/h**2+ux[1:-1]; hi=-NU/h**2+u[1:-1]/(2*h)
 L=np.diag(di)+np.diag(hi[:-1],1)+np.diag(lo[1:],-1); rhs=-res[1:-1].copy(); rhs[0]-=lo[0]*bc[0]; rhs[-1]-=hi[-1]*bc[1]
 return np.r_[bc[0],np.linalg.solve(L,rhs),bc[1]]
def main():
 tx=(np.arange(100)+.5)/100; x=np.linspace(0,1,401); h=x[1]-x[0]
 ue=lambda z:np.sin(np.pi*z)+.35*np.sin(3*np.pi*z)
 due=lambda z:np.pi*np.cos(np.pi*z)+1.05*np.pi*np.cos(3*np.pi*z)
 d2ue=lambda z:-np.pi**2*np.sin(np.pi*z)-3.15*np.pi**2*np.sin(3*np.pi*z)
 forcing=lambda z:-NU*d2ue(z)+ue(z)*due(z)
 ft=forcing(tx); fe=forcing(x); target=ue(x); rows=[]; penalties=(.1,1.,10.)
 for seed in range(200,230):
  rng=np.random.default_rng(seed); w=rng.uniform(-3,3,HIDDEN); b=rng.uniform(-1,1,HIDDEN)
  phi,d1,d2=basis(tx,w,b); bp,_,_=basis(np.array([0.,1.]),w,b); pe,p1,p2=basis(x,w,b)
  for penalty in penalties:
   rp=np.sqrt(penalty)
   def fun(c):
    u=phi@c; ux=d1@c; return np.r_[-NU*(d2@c)+u*ux-ft,rp*(bp@c),np.sqrt(RIDGE)*c]
   def jac(c):
    u=phi@c; ux=d1@c; return np.vstack((-NU*d2+u[:,None]*d1+ux[:,None]*phi,rp*bp,np.sqrt(RIDGE)*np.eye(len(c))))
   opt=least_squares(fun,np.zeros(HIDDEN+1),jac=jac,max_nfev=500,xtol=1e-9,ftol=1e-9,gtol=1e-8)
   u,ux,uxx=pe@opt.x,p1@opt.x,p2@opt.x; residual=-NU*uxx+u*ux-fe; bc=(-float(u[0]),-float(u[-1])); err=np.abs(target-u)
   methods={'raw_residual':np.abs(residual),'linearized_residual_only':np.abs(defect(x,u,ux,residual,(0.,0.),h)),'linearized_boundary_aware':np.abs(defect(x,u,ux,residual,bc,h))}
   for name,score in methods.items():
    k=max(1,int(np.ceil(.1*(len(x)-2)))); sc=score[1:-1]; tr=err[1:-1]; rho=float(np.corrcoef(rankdata(sc),rankdata(tr))[0,1]); recall=float(len(set(np.argpartition(sc,-k)[-k:])&set(np.argpartition(tr,-k)[-k:]))/k)
    relerr=float(np.linalg.norm(target-u)/np.linalg.norm(target)); ratio=float(np.linalg.norm(score)/max(np.linalg.norm(err),1e-12))
    rows.append({'seed':seed,'bc_penalty':penalty,'method':name,'converged':int(opt.success),'nfev':opt.nfev,'training_residual_rms':float(np.sqrt(np.mean(fun(opt.x)[:len(tx)]**2))),'solution_rel_l2':relerr,'boundary_mismatch_l2':float(np.linalg.norm(bc)),'estimate_to_true_error_norm_ratio':ratio,'false_reassurance':int(relerr>.05 and ratio<.5),'spearman':rho,'top10_recall':recall,'map_mae':float(np.mean(np.abs(score-err)))})
 OUT.mkdir(exist_ok=True)
 with (OUT/'random_feature_multimode.csv').open('w',newline='',encoding='utf-8') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
 summary={'design':{'equation':'-0.1 u_xx + u u_x = f','exact_solution':'sin(pi*x)+0.35 sin(3 pi*x)','architecture':'10 fixed random tanh features, fitted output coefficients','seed_range':'200-229','boundary_penalties':penalties,'collocation_points':len(tx),'evaluation_points':len(x),'scope':'same nonlinear operator; unseen multi-frequency solution shape'},'groups':{}}
 for p in penalties:
  g={}; summary['groups'][str(p)]=g
  for name in ('raw_residual','linearized_residual_only','linearized_boundary_aware'):
   q=[r for r in rows if r['bc_penalty']==p and r['method']==name]; g[name]={k:{'mean':float(np.mean([r[k] for r in q])),'sd':float(np.std([r[k] for r in q],ddof=1))} for k in ('solution_rel_l2','training_residual_rms','boundary_mismatch_l2','estimate_to_true_error_norm_ratio','spearman','top10_recall','map_mae')}; g[name]['convergence_rate']=float(np.mean([r['converged'] for r in q])); g[name]['false_reassurance_rate']=float(np.mean([r['false_reassurance'] for r in q]))
  a=np.array([r['spearman'] for r in rows if r['bc_penalty']==p and r['method']=='linearized_boundary_aware']); b=np.array([r['spearman'] for r in rows if r['bc_penalty']==p and r['method']=='linearized_residual_only']); delta=a-b; test=wilcoxon(a,b,alternative='greater',method='auto'); rng=np.random.default_rng(852+p.__int__()); boot=np.mean(rng.choice(delta,size=(10000,len(delta)),replace=True),axis=1); g['paired_test']={'wilcoxon_stat':float(test.statistic),'p_one_sided':float(test.pvalue),'mean_spearman_delta':float(delta.mean()),'bootstrap_95_ci':[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))],'n':len(a)}
 (OUT/'random_feature_multimode.json').write_text(json.dumps(summary,indent=2),encoding='utf-8'); print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
