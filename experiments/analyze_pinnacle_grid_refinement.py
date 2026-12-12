"""Evaluate FDM defect-map grid sensitivity on the locked PINNacle Burgers seed holdout.
Run from benchmark/PINNacle with the pinned local environment.
"""
from pathlib import Path
import argparse,csv,hashlib,json,sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"benchmark/PINNacle"))
import deepxde as dde
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.stats import spearmanr,wilcoxon
from src.pde.burgers import Burgers1D

def solve(xs,ts,u,r,initial,boundary,nu):
 nx,nt=u.shape;dx=float(xs[1]-xs[0]);dt=float(ts[1]-ts[0]);c=np.zeros_like(u);c[:,0]=initial;c[0,:]=boundary[0];c[-1,:]=boundary[1];n=nx-2;i=np.arange(1,nx-1)
 for k in range(1,nt):
  adv=u[i,k];ux=np.gradient(u[:,k],dx,edge_order=2)[i];lo=-adv/(2*dx)-nu/dx**2;di=1/dt+ux+2*nu/dx**2;hi=adv/(2*dx)-nu/dx**2
  A=diags([lo[1:],di,hi[:-1]],[-1,0,1],shape=(n,n),format="csc");rhs=-r[i,k]+c[i,k-1]/dt;rhs[0]-=lo[0]*c[0,k];rhs[-1]-=hi[-1]*c[-1,k];c[i,k]=spsolve(A,rhs)
 return c
def rank(y,s):return float(spearmanr(y.ravel(),s.ravel()).statistic)
def top(y,s):
 k=int(np.ceil(y.size*.1));a=set(np.argpartition(y.ravel(),-k)[-k:]);b=set(np.argpartition(s.ravel(),-k)[-k:]);return len(a&b)/k
def bootstrap(v,seed=20261212):
 v=np.asarray(v,float);rng=np.random.default_rng(seed);boot=np.mean(rng.choice(v,size=(10000,len(v)),replace=True),axis=1);return {"mean":float(v.mean()),"sd":float(v.std(ddof=1)),"bootstrap_95_ci":np.quantile(boot,[.025,.975]).tolist()}
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--seeds",nargs="+",type=int,default=list(range(56,71)));args=ap.parse_args();dde.config.set_default_float("float32");pde=Burgers1D();ref=pde.ref_data;xs=np.unique(ref[:,0]);ts=np.unique(ref[:,1]);truth=ref[:,2].reshape(len(xs),len(ts));nx,nt=truth.shape;nu=.01/np.pi
 meshes=((1,1),(2,2),(2,4));rows=[]
 for seed in args.seeds:
  matches=list(Path("runs").glob(f"*-research_1000_seed{seed}"));assert len(matches)==1,(seed,matches);ckpt=matches[0]/"0-0/1000.pt";ch=hashlib.sha256(ckpt.read_bytes()).hexdigest()
  net=dde.nn.FNN([2,20,20,1],"tanh","Glorot normal").float();model=pde.create_model(net);model.compile("adam",lr=1e-3);model.restore(str(ckpt),verbose=0);net.eval()
  for sx,st in meshes:
   xf=np.linspace(xs[0],xs[-1],(nx-1)*sx+1);tf=np.linspace(ts[0],ts[-1],(nt-1)*st+1);X,T=np.meshgrid(xf,tf,indexing="ij");points=np.column_stack((X.ravel(),T.ravel()));z=torch.tensor(points,dtype=torch.float32,requires_grad=True);out=net(z);g=torch.autograd.grad(out.sum(),z,create_graph=True)[0];ux,ut=g[:,0],g[:,1];uxx=torch.autograd.grad(ux.sum(),z)[0][:,0];rf=(ut+out[:,0]*ux-nu*uxx).detach().numpy().reshape(len(xf),len(tf));u=out[:,0].detach().numpy().reshape(len(xf),len(tf));init=np.sin(-np.pi*xf)-u[:,0];bc=(-u[0,:],-u[-1,:]);c0=solve(xf,tf,u,rf,np.zeros(len(xf)),(np.zeros(len(tf)),np.zeros(len(tf))),nu);cb=solve(xf,tf,u,rf,init,bc,nu);ii=np.arange(1,nx-1)*sx;jj=np.arange(1,nt)*st;err=truth[1:-1,1:]-u[np.ix_(ii,jj)];scores={"residual":np.abs(rf[np.ix_(ii,jj)]),"linearized_zero_constraint":np.abs(c0[np.ix_(ii,jj)]),"linearized_boundary_aware":np.abs(cb[np.ix_(ii,jj)])}
   for method,score in scores.items():
    corr=score if method=="residual" else score;ratio=None if method=="residual" else float(np.linalg.norm(corr)/max(np.linalg.norm(err),1e-12));rows.append({"seed":seed,"checkpoint_sha256":ch,"space_factor":sx,"time_factor":st,"dx":float(xf[1]-xf[0]),"dt":float(tf[1]-tf[0]),"method":method,"spearman_abs_error":rank(np.abs(err),score),"top_decile_recall":top(np.abs(err),score),"correction_norm_ratio":ratio})
 methods=("residual","linearized_zero_constraint","linearized_boundary_aware");summary={"experiment":"E014","purpose":"FDM grid-refinement robustness check on the locked E013 PINNacle Burgers seed holdout","seeds":args.seeds,"meshes":[{"space_factor":a,"time_factor":b,"dx":0.02/a,"dt":0.1/b} for a,b in meshes],"scoring":"coarse COMSOL nodes, interior x and t>0 only; fine-grid correction/residual sampled at matching coarse nodes","records":rows,"statistics":{}}
 tests=[]
 for sx,st in meshes:
  key=f"space{sx}_time{st}";subset=[r for r in rows if r["space_factor"]==sx and r["time_factor"]==st];summary["statistics"][key]={}
  for method in methods:
   q=[r for r in subset if r["method"]==method];summary["statistics"][key][method]={"spearman":bootstrap([r["spearman_abs_error"] for r in q]),"top_decile_recall":bootstrap([r["top_decile_recall"] for r in q]),"correction_norm_ratio":None if method=="residual" else bootstrap([r["correction_norm_ratio"] for r in q])}
  by={m:{r["seed"]:r["spearman_abs_error"] for r in subset if r["method"]==m} for m in methods}
  for base in methods[:2]:
   d=np.array([by["linearized_boundary_aware"][seed]-by[base][seed] for seed in args.seeds]);p=float(wilcoxon(d,alternative="greater",method="exact").pvalue);tests.append((key,base,p));bt=bootstrap(d);summary["statistics"][key]["boundary_aware_minus_"+base]={"paired_mean_difference":bt["mean"],"paired_bootstrap_95_ci":bt["bootstrap_95_ci"],"wilcoxon_one_sided_p":p,"wins":int((d>0).sum()),"n":len(d)}
 ordered=sorted(tests,key=lambda q:q[2]);run=0.0
 for rank_idx,(key,base,p) in enumerate(ordered):
  run=max(run,min(1.0,(len(ordered)-rank_idx)*p));summary["statistics"][key]["boundary_aware_minus_"+base]["wilcoxon_holm_adjusted_p"]=run
 (ROOT/"results/pinnacle_burgers_grid_refinement.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
 with (ROOT/"results/pinnacle_burgers_grid_refinement.csv").open("w",newline="",encoding="utf-8") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(json.dumps(summary["statistics"],indent=2))
if __name__=="__main__":main()
