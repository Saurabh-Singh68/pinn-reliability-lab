"""Stress the nonlinear defect estimator over amplitude/viscosity regimes."""
from pathlib import Path
import sys
import csv,json
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import rankdata,wilcoxon,spearmanr

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results'; RIDGE=1e-5; PENALTY=.1
def basis(x,w,b):
 z=x[:,None]*w[None,:]+b[None,:]; t=np.tanh(z); s=1-t*t
 return np.column_stack((np.ones(len(x)),t)),np.column_stack((np.zeros(len(x)),s*w[None,:])),np.column_stack((np.zeros(len(x)),-2*t*s*w[None,:]**2))
def rank(a,b): return float(np.corrcoef(rankdata(a),rankdata(b))[0,1])
def recall(a,b):
 k=max(1,int(np.ceil(.1*len(a)))); return len(set(np.argpartition(a,-k)[-k:])&set(np.argpartition(b,-k)[-k:]))/k
def main():
 offset=int(sys.argv[1]) if len(sys.argv)>1 else 0
 tx=(np.arange(100)+.5)/100; x=np.linspace(0,1,401); h=x[1]-x[0]; rows=[]; hidden=10
 for nu in (.1,.03,.01):
  for amp in (.5,1.,2.):
   exact=amp*np.sin(np.pi*x); ftr=nu*amp*np.pi**2*np.sin(np.pi*tx)+amp**2*np.pi*np.sin(np.pi*tx)*np.cos(np.pi*tx)
   fev=nu*amp*np.pi**2*np.sin(np.pi*x)+amp**2*np.pi*np.sin(np.pi*x)*np.cos(np.pi*x); strength=amp/nu
   for seed in range(offset,offset+20):
    rng=np.random.default_rng(seed); w=rng.uniform(-3,3,hidden); b=rng.uniform(-1,1,hidden)
    phi,d1,d2=basis(tx,w,b); bp,_,_=basis(np.array([0.,1.]),w,b); pe,p1,p2=basis(x,w,b)
    def fun(c):
     u=phi@c; ux=d1@c; return np.r_[-nu*(d2@c)+u*ux-ftr,np.sqrt(PENALTY)*(bp@c),np.sqrt(RIDGE)*c]
    def jac(c):
     u=phi@c; ux=d1@c; return np.vstack((-nu*d2+u[:,None]*d1+ux[:,None]*phi,np.sqrt(PENALTY)*bp,np.sqrt(RIDGE)*np.eye(len(c))))
    opt=least_squares(fun,np.zeros(hidden+1),jac=jac,max_nfev=500,xtol=1e-10,ftol=1e-10,gtol=1e-10)
    pred=pe@opt.x; dp=p1@opt.x; ddp=p2@opt.x; residual=-nu*ddp+pred*dp-fev
    bc=(-float(pred[0]),-float(pred[-1])); m=len(x)-1; lo=-nu/h**2-pred[1:-1]/(2*h); di=2*nu/h**2+dp[1:-1]; hi=-nu/h**2+pred[1:-1]/(2*h)
    L=np.diag(di)+np.diag(hi[:-1],1)+np.diag(lo[1:],-1); cond=float(np.linalg.cond(L))
    def solve(bcv):
     rhs=-residual[1:-1].copy(); rhs[0]-=lo[0]*bcv[0]; rhs[-1]-=hi[-1]*bcv[1]
     return np.r_[bcv[0],np.linalg.solve(L,rhs),bcv[1]]
    err=exact-pred; derr=amp*np.pi*np.cos(np.pi*x)-dp; est=solve(bc); est0=solve((0.,0.)); vals={
     'raw_residual':np.abs(residual),'linearized_residual_only':np.abs(est0),'linearized_boundary_aware':np.abs(est)}
    er=np.abs(err)[1:-1]
    train_rmse=float(np.sqrt(np.mean(fun(opt.x)[:len(tx)]**2)))
    for name,score in vals.items():
     sc=score[1:-1]; d_est=np.gradient(est,h); rows.append({'nu':nu,'amplitude':amp,'nonlinearity_ratio_A_over_nu':strength,'seed':seed,'method':name,'converged':int(opt.success),'nfev':opt.nfev,'training_residual_rms':train_rmse,'solution_rel_l2':float(np.linalg.norm(err)/np.linalg.norm(exact)),'boundary_mismatch_l2':float(np.linalg.norm(bc)),'linearized_operator_cond':cond,'nonlinear_remainder_rel':float(np.linalg.norm(err*derr)/max(np.linalg.norm(residual),1e-12)),'estimated_remainder_proxy':float(np.linalg.norm(est*d_est)/max(np.linalg.norm(residual),1e-12)),'estimate_to_true_error_norm_ratio':float(np.linalg.norm(est)/max(np.linalg.norm(err),1e-12)),'false_reassurance':int(np.linalg.norm(err)/np.linalg.norm(exact)>.05 and np.linalg.norm(est)<.5*np.linalg.norm(err)) if name=='linearized_boundary_aware' else 0,'spearman':rank(sc,er),'top10_recall':recall(sc,er),'map_mae':float(np.mean(np.abs(sc-er)))})
 OUT.mkdir(exist_ok=True)
 stem='nonlinearity_stress' if offset==0 else f'nonlinearity_stress_seed{offset}'
 with (OUT/f'{stem}.csv').open('w',newline='',encoding='utf-8') as f:
  wri=csv.DictWriter(f,fieldnames=list(rows[0])); wri.writeheader(); wri.writerows(rows)
 summary={'design':{'equation':'-nu*u_xx + u*u_x = f; u=A sin(pi*x)','seeds_per_regime':20,'seed_start':offset,'viscosities':[.1,.03,.01],'amplitudes':[.5,1.,2.],'boundary_penalty':PENALTY,'hidden_features':hidden,'collocation_points':100,'evaluation_points':401,'false_reassurance_definition':'relative solution L2 > 0.05 and estimated correction L2 < 0.5 times true error L2','scope':'manufactured nonlinear random-feature PINN stress test'},'groups':{}}
 for nu in (.1,.03,.01):
  for amp in (.5,1.,2.):
   key=f'nu={nu},A={amp}'; summary['groups'][key]={}; rr=[r for r in rows if r['nu']==nu and r['amplitude']==amp]
   for method in ('raw_residual','linearized_residual_only','linearized_boundary_aware'):
    q=[r for r in rr if r['method']==method]; summary['groups'][key][method]={m:{'mean':float(np.mean([z[m] for z in q])),'sd':float(np.std([z[m] for z in q],ddof=1))} for m in ('solution_rel_l2','spearman','top10_recall','map_mae')}
   a=np.array([r['spearman'] for r in rr if r['method']=='linearized_boundary_aware']); b=np.array([r['spearman'] for r in rr if r['method']=='linearized_residual_only']); delta=a-b; t=wilcoxon(a,b,alternative='greater',method='auto'); brng=np.random.default_rng(20261212+int(nu*10000)+int(amp*100)); boot=np.mean(brng.choice(delta,size=(10000,len(delta)),replace=True),axis=1)
   summary['groups'][key]['diagnostics']={'nonlinearity_ratio_A_over_nu':amp/nu,'mean_operator_condition':float(np.mean([r['linearized_operator_cond'] for r in rr if r['method']=='linearized_boundary_aware'])),'mean_nonlinear_remainder_ratio':float(np.mean([r['nonlinear_remainder_rel'] for r in rr if r['method']=='linearized_boundary_aware'])),'false_reassurance_rate':float(np.mean([r['false_reassurance'] for r in rr if r['method']=='linearized_boundary_aware'])),'wilcoxon_stat':float(t.statistic),'wilcoxon_p_one_sided':float(t.pvalue),'mean_paired_spearman_delta':float(delta.mean()),'bootstrap_95_ci_delta':[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))],'n':len(a)}
 aware=[r for r in rows if r['method']=='linearized_boundary_aware']
 summary['diagnostic_associations']={}
 for name,key in [('condition','linearized_operator_cond'),('nonlinear_remainder','nonlinear_remainder_rel'),('estimated_remainder_proxy','estimated_remainder_proxy'),('training_residual','training_residual_rms')]:
  xx=np.log10(np.maximum([r[key] for r in aware],1e-15)); yy=[r['solution_rel_l2'] for r in aware]
  summary['diagnostic_associations'][name+'_vs_true_solution_error_spearman']={'rho':float(spearmanr(xx,yy).statistic),'n':len(aware)}
 summary['false_reassurance_cases']=[{k:r[k] for k in ('nu','amplitude','seed','training_residual_rms','solution_rel_l2','estimate_to_true_error_norm_ratio','linearized_operator_cond','nonlinear_remainder_rel')} for r in aware if r['false_reassurance']]
 (OUT/f'{stem}.json').write_text(json.dumps(summary,indent=2),encoding='utf-8'); print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
