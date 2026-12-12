"""Evaluate E006 conditioning warnings across correction-grid resolutions."""
from pathlib import Path
import csv
import numpy as np
from scipy.optimize import least_squares
from allen_cahn_random_features import NU,HIDDEN,RIDGE,basis,estimate

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results'
GRIDS=(101,201,401,801); STARTS=(400,500,600); PENALTY=1.0
def main():
 tx=(np.arange(120)+.5)/120; ft=NU*np.pi**2*np.sin(np.pi*tx)+np.sin(np.pi*tx)**3-np.sin(np.pi*tx); rows=[]
 for start in STARTS:
  for seed in range(start,start+30):
   rng=np.random.default_rng(seed); w=rng.uniform(-3,3,HIDDEN); b=rng.uniform(-1,1,HIDDEN); phi,d1,d2=basis(tx,w,b); bp,_,_=basis(np.array([0.,1.]),w,b); rp=np.sqrt(PENALTY)
   def fun(c):
    u=phi@c; return np.r_[-NU*(d2@c)+u**3-u-ft,rp*(bp@c),np.sqrt(RIDGE)*c]
   def jac(c):
    u=phi@c; return np.vstack((-NU*d2+(3*u*u-1)[:,None]*phi,rp*bp,np.sqrt(RIDGE)*np.eye(len(c))))
   opt=least_squares(fun,np.zeros(HIDDEN+1),jac=jac,max_nfev=1500,xtol=1e-8,ftol=1e-8,gtol=1e-4)
   train_rms=float(np.sqrt(np.mean(fun(opt.x)[:len(tx)]**2)))
   for ng in GRIDS:
    x=np.linspace(0,1,ng); h=x[1]-x[0]; exact=np.sin(np.pi*x); f=NU*np.pi**2*np.sin(np.pi*x)+np.sin(np.pi*x)**3-np.sin(np.pi*x); pe,_,p2=basis(x,w,b); u=pe@opt.x; res=-NU*(p2@opt.x)+u**3-u-f; bc=(-float(u[0]),-float(u[-1])); corr,cond=estimate(x,u,res,bc,h); err=exact-u; ratio=float(np.linalg.norm(corr)/max(np.linalg.norm(err),1e-12)); rel=float(np.linalg.norm(err)/np.linalg.norm(exact))
    rows.append({'seed_range_start':start,'seed':seed,'eval_grid_points':ng,'h':h,'fit_converged':int(opt.success),'training_residual_rms':train_rms,'solution_rel_l2':rel,'boundary_mismatch_l2':float(np.linalg.norm(bc)),'raw_condition_number':cond,'h2_scaled_condition':cond*h*h,'estimate_to_true_error_norm_ratio':ratio,'false_reassurance':int(rel>.05 and ratio<.5)})
 OUT.mkdir(exist_ok=True)
 with (OUT/'condition_grid_sweep.csv').open('w',newline='',encoding='utf-8') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
 print('records',len(rows),'fits',len(rows)//len(GRIDS),'converged_fits',sum({(r['seed_range_start'],r['seed']):r['fit_converged'] for r in rows}.values()),'grids',GRIDS)
if __name__=='__main__':main()
