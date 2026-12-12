"""Evaluate soft-boundary FDM defect maps on PINNacle's COMSOL Burgers trajectory.
Run with PINNacle's project-local Python, from benchmark/PINNacle.
"""
from pathlib import Path
import argparse, csv, hashlib, json
import sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"benchmark/PINNacle"))
import deepxde as dde
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.stats import spearmanr, wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.pde.burgers import Burgers1D
RUN_ROOT=Path("runs")

def solve_map(xs,ts,u,r,initial,boundary,nu):
 nx,nt=u.shape; dx=float(xs[1]-xs[0]); dt=float(ts[1]-ts[0]); c=np.zeros_like(u); c[:,0]=initial
 c[0,:]=boundary[0]; c[-1,:]=boundary[1]
 n=nx-2; i=np.arange(1,nx-1)
 for k in range(1,nt):
  adv=u[i,k]; ux=np.gradient(u[:,k],dx,edge_order=2)[i]
  lo=-adv/(2*dx)-nu/dx**2; di=1/dt+ux+2*nu/dx**2; hi=adv/(2*dx)-nu/dx**2
  A=diags([lo[1:],di,hi[:-1]],[-1,0,1],shape=(n,n),format="csc")
  rhs=-r[i,k]+c[i,k-1]/dt
  rhs[0]-=lo[0]*c[0,k]; rhs[-1]-=hi[-1]*c[-1,k]
  c[i,k]=spsolve(A,rhs)
 return c

def ranks(y,s): return float(spearmanr(y.ravel(),s.ravel()).statistic)
def top_recall(y,s):
 k=int(np.ceil(y.size*.1)); true_idx=set(np.argpartition(y.ravel(),-k)[-k:]); pred_idx=set(np.argpartition(s.ravel(),-k)[-k:]); return len(true_idx & pred_idx)/k
def main():
 parser=argparse.ArgumentParser(); parser.add_argument("--seeds",nargs="+",type=int,required=True); parser.add_argument("--output",required=True); args=parser.parse_args(); seeds=tuple(args.seeds); prefix=args.output
 dde.config.set_default_float("float32"); pde=Burgers1D(); ref=pde.ref_data; xs=np.unique(ref[:,0]); ts=np.unique(ref[:,1]); nx,nt=len(xs),len(ts)
 assert ref.shape==(nx*nt,3) and np.allclose(ref[:,0].reshape(nx,nt),xs[:,None]) and np.allclose(ref[:,1].reshape(nx,nt),ts[None,:])
 truth=ref[:,2].reshape(nx,nt); nu=.01/np.pi; rows=[]; maps={}
 for seed in seeds:
  matches=list(RUN_ROOT.glob(f"*-research_1000_seed{seed}")); assert len(matches)==1,(seed,matches)
  ckpt=matches[0]/"0-0/1000.pt"; checkpoint_hash=hashlib.sha256(ckpt.read_bytes()).hexdigest(); net=dde.nn.FNN([2,20,20,1],"tanh","Glorot normal").float(); model=pde.create_model(net); model.compile("adam",lr=1e-3); model.restore(str(ckpt),verbose=0); net.eval()
  z=torch.tensor(ref[:,:2],dtype=torch.float32,requires_grad=True); pred=net(z); g=torch.autograd.grad(pred.sum(),z,create_graph=True)[0]; ux,ut=g[:,0],g[:,1]; uxx=torch.autograd.grad(ux.sum(),z)[0][:,0]; residual=(ut+pred[:,0]*ux-nu*uxx).detach().numpy().reshape(nx,nt); u=pred[:,0].detach().numpy().reshape(nx,nt); err=truth-u
  init=np.sin(-np.pi*xs)-u[:,0]; bc0=-u[0,:]; bc1=-u[-1,:]
  c0=solve_map(xs,ts,u,residual,np.zeros(nx),np.zeros(nt),nu)
  cb=solve_map(xs,ts,u,residual,init,(bc0,bc1),nu)
  eval_err=np.abs(err[1:-1,1:]); eval_truth=truth[1:-1,1:]
  for method,score in (("residual",np.abs(residual[1:-1,1:])),("linearized_zero_constraint",np.abs(c0[1:-1,1:])),("linearized_boundary_aware",np.abs(cb[1:-1,1:]))):
   correction=c0[1:-1,1:] if method=="linearized_zero_constraint" else cb[1:-1,1:]
   rows.append({"seed":seed,"checkpoint_sha256":checkpoint_hash,"method":method,"spearman_abs_error":ranks(eval_err,score),"top_decile_recall":top_recall(eval_err,score),"correction_norm_ratio":float(np.linalg.norm(correction)/max(np.linalg.norm(err[1:-1,1:]),1e-12)) if method!="residual" else None,"relative_l2_error":float(np.linalg.norm(err[1:-1,1:])/np.linalg.norm(eval_truth))})
  maps[seed]=(err,residual,c0,cb,u)
 summary={"experiment":"E013","split":prefix,"data":"PINNacle bundled COMSOL 6.0 Burgers1D reference trajectory","benchmark_commit":"6f8d69c9c84c41d19644e4ceebdc64c4a11d3adf","seeds":list(seeds),"trained_model":"vanilla PINN, Adam, 1,000 steps, 20x2 tanh, CPU","n_grid":int(nx*nt),"grid_shape":[nx,nt],"scoring_domain":"interior spatial nodes and times t>0; prescribed boundary/initial values excluded from estimator score","equation":"u_t + u*u_x - (0.01/pi)*u_xx = 0","estimator":"backward-Euler finite-difference solve of local linearized defect equation; boundary-aware variant uses known initial/boundary target mismatch","caveats":"one PDE, one COMSOL reference, one short-budget architecture; correction temporal discretization is coarse (dt=0.1); a single benchmark case cannot establish broad generalization or contribution","records":rows}
 by={m:{q["seed"]:q for q in rows if q["method"]==m} for m in ("residual","linearized_zero_constraint","linearized_boundary_aware")}
 for method in ("residual","linearized_zero_constraint","linearized_boundary_aware"):
  vals=[q["spearman_abs_error"] for q in rows if q["method"]==method]; summary[method+"_spearman_mean"]=float(np.mean(vals)); summary[method+"_spearman_sd"]=float(np.std(vals,ddof=1))
 if len(seeds)>1:
  rng=np.random.default_rng(20261212)
  tests=[]
  for baseline in ("residual","linearized_zero_constraint"):
   d=np.array([by["linearized_boundary_aware"][s]["spearman_abs_error"]-by[baseline][s]["spearman_abs_error"] for s in seeds]); boots=np.mean(rng.choice(d,size=(10000,len(d)),replace=True),axis=1)
   pval=float(wilcoxon(d,alternative="greater",method="exact").pvalue); tests.append((baseline,pval))
   summary["boundary_aware_minus_"+baseline]={"mean_paired_spearman_difference":float(d.mean()),"paired_bootstrap_95_ci":np.quantile(boots,[.025,.975]).tolist(),"wilcoxon_one_sided_p":pval,"n_seeds":len(d)}
  ordered=sorted(tests,key=lambda x:x[1]); adjusted={}; running=0.0
  for rank,(name,pval) in enumerate(ordered):
   running=max(running,min(1.0,(len(ordered)-rank)*pval)); adjusted[name]=running
  for name,pval in adjusted.items(): summary["boundary_aware_minus_"+name]["wilcoxon_holm_adjusted_p"]=pval
 for metric in ("spearman_abs_error","top_decile_recall","correction_norm_ratio"):
  summary[metric+"_by_method"]={}
  for method in ("residual","linearized_zero_constraint","linearized_boundary_aware"):
   vals=np.array([q[metric] for q in rows if q["method"]==method and q[metric] is not None])
   if len(vals)==0:
    summary[metric+"_by_method"][method]=None
    continue
   boot=np.mean(np.random.default_rng(20261212).choice(vals,size=(10000,len(vals)),replace=True),axis=1)
   summary[metric+"_by_method"][method]={"mean":float(vals.mean()),"sd":float(vals.std(ddof=1)),"bootstrap_95_ci_of_mean":np.quantile(boot,[.025,.975]).tolist()}
 (ROOT/f"results/{prefix}.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
 with (ROOT/f"results/{prefix}.csv").open("w",newline="",encoding="utf-8") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 if 41 in maps:
  err,res,c0,cb,u=maps[41]; X,T=np.meshgrid(ts,xs); fig,ax=plt.subplots(1,4,figsize=(15,3.6),constrained_layout=True)
  for a,z,title in zip(ax,(np.abs(err),np.abs(res),np.abs(c0),np.abs(cb)),("True |error|","|PDE residual|","|Linearized correction|","|Boundary-aware correction|")):
   im=a.pcolormesh(X,T,z,shading="auto",cmap="magma");a.set_title(title);a.set_xlabel("t");a.set_ylabel("x");fig.colorbar(im,ax=a)
  fig.savefig(ROOT/f"results/{prefix}_seed41.png",dpi=160);plt.close(fig)
 print(json.dumps({k:v for k,v in summary.items() if k.endswith("spearman_mean") or k in ("seeds","grid_shape")},indent=2))
if __name__=="__main__": main()
