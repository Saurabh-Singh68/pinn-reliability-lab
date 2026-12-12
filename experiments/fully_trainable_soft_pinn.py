"""Fully trainable one-hidden-layer tanh PINN with an analytic Jacobian."""
from pathlib import Path
import csv,json
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import rankdata,wilcoxon

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results'; NU=.1; HIDDEN=6; RIDGE=1e-8
def forward_jac(x,p):
 c=p[0]; a=p[1:1+HIDDEN]; w=p[1+HIDDEN:1+2*HIDDEN]; b=p[1+2*HIDDEN:]
 z=x[:,None]*w+b; t=np.tanh(z); s=1-t*t
 u=c+t@a; ux=(s*w)@a; uxx=(-2*t*s*w*w)@a
 Ju=np.zeros((len(x),len(p))); Jx=np.zeros_like(Ju); Jxx=np.zeros_like(Ju)
 Ju[:,0]=1; Ju[:,1:1+HIDDEN]=t; Jx[:,1:1+HIDDEN]=s*w; Jxx[:,1:1+HIDDEN]=-2*t*s*w*w
 Ju[:,1+HIDDEN:1+2*HIDDEN]=a*s*x[:,None]
 Jx[:,1+HIDDEN:1+2*HIDDEN]=a*(s-2*t*s*x[:,None]*w)
 Jxx[:,1+HIDDEN:1+2*HIDDEN]=-2*a*(s*(1-3*t*t)*x[:,None]*w*w+2*t*s*w)
 Ju[:,1+2*HIDDEN:]=a*s
 Jx[:,1+2*HIDDEN:]=-2*a*t*s*w
 Jxx[:,1+2*HIDDEN:]=-2*a*w*w*s*(1-3*t*t)
 return u,ux,uxx,Ju,Jx,Jxx
def metrics(q,t):
 k=max(1,int(np.ceil(.1*len(t)))); return float(np.corrcoef(rankdata(q),rankdata(t))[0,1]),float(len(set(np.argpartition(q,-k)[-k:])&set(np.argpartition(t,-k)[-k:]))/k),float(np.mean(np.abs(q-t)))
def correction(x,u,ux,res,bc,h):
 nu=NU; n=len(x)-1; lo=-nu/h**2-u[1:-1]/(2*h); di=2*nu/h**2+ux[1:-1]; hi=-nu/h**2+u[1:-1]/(2*h)
 L=np.diag(di)+np.diag(hi[:-1],1)+np.diag(lo[1:],-1); rhs=-res[1:-1].copy(); rhs[0]-=lo[0]*bc[0]; rhs[-1]-=hi[-1]*bc[1]
 return np.r_[bc[0],np.linalg.solve(L,rhs),bc[1]]
def main():
 tx=(np.arange(100)+.5)/100; x=np.linspace(0,1,401); h=x[1]-x[0]
 uexact=lambda z:np.sin(np.pi*z)+.35*np.sin(3*np.pi*z)
 duexact=lambda z:np.pi*np.cos(np.pi*z)+1.05*np.pi*np.cos(3*np.pi*z)
 d2uexact=lambda z:-np.pi**2*np.sin(np.pi*z)-3.15*np.pi**2*np.sin(3*np.pi*z)
 f=lambda z:-NU*d2uexact(z)+uexact(z)*duexact(z)
 ft=f(tx); fe=f(x); exact=uexact(x); rows=[]; penalties=(.1,1.,10.)
 for seed in range(30):
  rng=np.random.default_rng(seed+3000); init=np.r_[0.,rng.normal(0,.1,HIDDEN),rng.uniform(-1,1,HIDDEN),rng.uniform(-1,1,HIDDEN)]
  for penalty in penalties:
   rp=np.sqrt(penalty)
   def fun(p):
    u,ux,uxx,*_=forward_jac(tx,p); return np.r_[-NU*uxx+u*ux-ft,rp*forward_jac(np.array([0.,1.]),p)[0],np.sqrt(RIDGE)*p]
   def jac(p):
    u,ux,uxx,Ju,Jx,Jxx=forward_jac(tx,p); _,_,_,Jbc,_,_=forward_jac(np.array([0.,1.]),p)
    return np.vstack((-NU*Jxx+ux[:,None]*Ju+u[:,None]*Jx,rp*Jbc,np.sqrt(RIDGE)*np.eye(len(p))))
   opt=least_squares(fun,init,jac=jac,max_nfev=1000,xtol=1e-8,ftol=1e-8,gtol=1e-4)
   u,ux,uxx,*_=forward_jac(x,opt.x); res=-NU*uxx+u*ux-fe; bc=(-float(u[0]),-float(u[-1])); err=exact-u
   est=correction(x,u,ux,res,bc,h); est0=correction(x,u,ux,res,(0.,0.),h)
   for name,score in [('raw_residual',np.abs(res)),('linearized_residual_only',np.abs(est0)),('linearized_boundary_aware',np.abs(est))]:
    rho,rec,mae=metrics(score[1:-1],np.abs(err[1:-1])); rows.append({'seed':seed,'bc_penalty':penalty,'method':name,'converged':int(opt.success),'nfev':opt.nfev,'training_residual_rms':float(np.sqrt(np.mean(fun(opt.x)[:len(tx)]**2))),'solution_rel_l2':float(np.linalg.norm(err)/np.linalg.norm(exact)),'boundary_mismatch_l2':float(np.linalg.norm(bc)),'spearman':rho,'top10_recall':rec,'map_mae':mae})
 OUT.mkdir(exist_ok=True)
 with (OUT/'fully_trainable_soft_pinn.csv').open('w',newline='',encoding='utf-8') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
 summary={'design':{'equation':'-0.1 u_xx + u u_x = f; exact u=sin(pi*x)+0.35 sin(3 pi*x), zero Dirichlet','architecture':'1-6-1 tanh MLP; all weights and biases trainable','seeds':30,'penalties':penalties,'collocation_points':100,'evaluation_points':401,'optimizer':'SciPy least_squares with analytic full parameter Jacobian; max_nfev=1000; xtol=ftol=1e-8; gtol=1e-4','scope':'shallow fully trainable PINN; one manufactured nonlinear PDE'},'groups':{}}
 for p in penalties:
  g={}; summary['groups'][str(p)]=g
  for method in ('raw_residual','linearized_residual_only','linearized_boundary_aware'):
   q=[r for r in rows if r['bc_penalty']==p and r['method']==method]; g[method]={k:{'mean':float(np.mean([r[k] for r in q])),'sd':float(np.std([r[k] for r in q],ddof=1))} for k in ('solution_rel_l2','training_residual_rms','boundary_mismatch_l2','spearman','top10_recall','map_mae')}; g[method]['convergence_rate']=float(np.mean([r['converged'] for r in q]))
  aa=[r['spearman'] for r in rows if r['bc_penalty']==p and r['method']=='linearized_boundary_aware']; bb=[r['spearman'] for r in rows if r['bc_penalty']==p and r['method']=='linearized_residual_only']; test=wilcoxon(aa,bb,alternative='greater',method='auto'); rng=np.random.default_rng(719+p.__int__()); delta=np.array(aa)-np.array(bb); boot=np.mean(rng.choice(delta,size=(10000,len(delta)),replace=True),axis=1); g['paired_test']={'wilcoxon_stat':float(test.statistic),'p_one_sided':float(test.pvalue),'mean_delta':float(delta.mean()),'bootstrap_95_ci':[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))],'n':len(aa)}
 (OUT/'fully_trainable_soft_pinn.json').write_text(json.dumps(summary,indent=2),encoding='utf-8'); print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
