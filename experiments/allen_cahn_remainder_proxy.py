"""Compute an observable nonlinear Taylor-remainder proxy on Allen-Cahn seeds."""
from pathlib import Path
import csv
import numpy as np
from scipy.optimize import least_squares
from allen_cahn_random_features import NU,HIDDEN,RIDGE,basis,estimate

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results'
def main():
 tx=(np.arange(120)+.5)/120; ft=NU*np.pi**2*np.sin(np.pi*tx)+np.sin(np.pi*tx)**3-np.sin(np.pi*tx); rows=[]
 for start in (400,500,600):
  for seed in range(start,start+30):
   rng=np.random.default_rng(seed); w=rng.uniform(-3,3,HIDDEN); b=rng.uniform(-1,1,HIDDEN); phi,d1,d2=basis(tx,w,b); bp,_,_=basis(np.array([0.,1.]),w,b); rp=1.0
   def fun(c):
    u=phi@c; return np.r_[-NU*(d2@c)+u**3-u-ft,rp*(bp@c),np.sqrt(RIDGE)*c]
   def jac(c):
    u=phi@c; return np.vstack((-NU*d2+(3*u*u-1)[:,None]*phi,rp*bp,np.sqrt(RIDGE)*np.eye(len(c))))
   opt=least_squares(fun,np.zeros(HIDDEN+1),jac=jac,max_nfev=1500,xtol=1e-8,ftol=1e-8,gtol=1e-4)
   x=np.linspace(0,1,401); h=x[1]-x[0]; exact=np.sin(np.pi*x); f=NU*np.pi**2*np.sin(np.pi*x)+np.sin(np.pi*x)**3-np.sin(np.pi*x); pe,_,p2=basis(x,w,b); u=pe@opt.x; res=-NU*(p2@opt.x)+u**3-u-f; bc=(-float(u[0]),-float(u[-1])); c,cond=estimate(x,u,res,bc,h); err=exact-u; remainder=3*u*c*c+c**3; true_err_rem=3*u*err*err+err**3
   rows.append({'seed_range_start':start,'seed':seed,'converged':int(opt.success),'training_residual_rms':float(np.sqrt(np.mean(fun(opt.x)[:len(tx)]**2))),'solution_rel_l2':float(np.linalg.norm(err)/np.linalg.norm(exact)),'condition_number':cond,'correction_error_norm_ratio':float(np.linalg.norm(c)/max(np.linalg.norm(err),1e-12)),'estimated_remainder_proxy':float(np.linalg.norm(remainder)/max(np.linalg.norm(res),1e-12)),'true_remainder_ratio_oracle':float(np.linalg.norm(true_err_rem)/max(np.linalg.norm(res),1e-12)),'false_reassurance':int(np.linalg.norm(err)/np.linalg.norm(exact)>.05 and np.linalg.norm(c)<.5*np.linalg.norm(err))})
 with (OUT/'allen_cahn_remainder_proxy.csv').open('w',newline='',encoding='utf-8') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
 print('rows',len(rows),'converged',sum(r['converged'] for r in rows))
if __name__=='__main__':main()
