"""Locked coarse-vs-2x2 correction-grid check on fresh default-architecture seeds."""
from pathlib import Path
import argparse,csv,hashlib,json,sys
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'benchmark/PINNacle'));sys.path.insert(0,str(ROOT/'experiments'))
import deepxde as dde
from src.pde.burgers import Burgers1D
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from diagnose_pinnacle_architecture_instability import solve

def main():
 p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=[72,73,74]);a=p.parse_args();dde.config.set_default_float('float32');problem=Burgers1D();ref=problem.ref_data;xs0=np.unique(ref[:,0]);ts0=np.unique(ref[:,1]);truth0=ref[:,2].reshape(len(xs0),len(ts0));rows=[]
 for seed in a.seeds:
  runs=[r for r in Path('runs').glob(f'*-research_arch100x5_seed{seed}_threads1') if (r/'0-0/1000.pt').exists()];assert len(runs)==1,(seed,runs);ck=runs[0]/'0-0/1000.pt';net=dde.nn.FNN([2]+[100]*5+[1],'tanh','Glorot normal').float();model=problem.create_model(net);model.compile('adam',lr=1e-3);model.restore(str(ck),verbose=0);net.eval()
  for sx,st in ((1,1),(2,2)):
   xs=np.linspace(xs0[0],xs0[-1],(len(xs0)-1)*sx+1);ts=np.linspace(ts0[0],ts0[-1],(len(ts0)-1)*st+1);X,T=np.meshgrid(xs,ts,indexing='ij');pts=np.column_stack((X.ravel(),T.ravel()));z=torch.tensor(pts,dtype=torch.float32,requires_grad=True);out=net(z);g=torch.autograd.grad(out.sum(),z,create_graph=True)[0];ux,ut=g[:,0],g[:,1];uxx=torch.autograd.grad(ux.sum(),z)[0][:,0];u=out[:,0].detach().numpy().reshape(len(xs),len(ts));res=(ut+out[:,0]*ux-(.01/np.pi)*uxx).detach().numpy().reshape(len(xs),len(ts));init=np.sin(-np.pi*xs)-u[:,0];bc=(-u[0,:],-u[-1,:]);corr,_=solve(xs,ts,u,res,init,bc);ii=np.arange(1,len(xs0)-1)*sx;jj=np.arange(1,len(ts0))*st;err=truth0[1:-1,1:]-u[np.ix_(ii,jj)];score=np.abs(corr[np.ix_(ii,jj)]);y=np.abs(err);k=int(np.ceil(y.size*.1));top=set(np.argpartition(y.ravel(),-k)[-k:]);pred=set(np.argpartition(score.ravel(),-k)[-k:]);rows.append({'seed':seed,'space_factor':sx,'time_factor':st,'checkpoint_sha256':hashlib.sha256(ck.read_bytes()).hexdigest(),'relative_l2_error':float(np.linalg.norm(err)/np.linalg.norm(truth0[1:-1,1:])),'spearman_abs_error':float(spearmanr(y.ravel(),score.ravel()).statistic),'top_decile_recall':len(top&pred)/k,'correction_norm_ratio':float(np.linalg.norm(score)/np.linalg.norm(y))})
 summary={'experiment':'E018 locked default-architecture mesh check','seeds':a.seeds,'split':'fresh seeds; seed 71 selected 2x2 refinement on development','architecture':'100x5 tanh, PINNacle Burgers1D, Adam 1,000 steps','meshes':[[1,1],[2,2]],'records':rows,'analysis':'Descriptive paired per-seed comparison; small n, no inferential test or broad generalization claim.'};(ROOT/'results/pinnacle_burgers_architecture_grid_holdout.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');
 with (ROOT/'results/pinnacle_burgers_architecture_grid_holdout.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 fig,axes=plt.subplots(1,3,figsize=(11,3.8),constrained_layout=True)
 for ax,key,title in zip(axes,("correction_norm_ratio","spearman_abs_error","top_decile_recall"),("Correction / true-error norm (log scale)","Spearman with |error|","Top-decile recall")):
  for seed in a.seeds:
   rr=[r for r in rows if r["seed"]==seed];rr=sorted(rr,key=lambda r:r["space_factor"]);ax.plot(["101x11","201x21"],[r[key] for r in rr],marker="o",label=f"seed {seed}")
  if key=="correction_norm_ratio":ax.set_yscale("log")
  ax.set_title(title);ax.set_xlabel("Correction grid");ax.grid(True,alpha=.25)
 axes[-1].legend(frameon=False,fontsize=8);fig.suptitle("100x5 Burgers PINNs: 2x2 mesh was fixed on seed 71",fontsize=11);fig.savefig(ROOT/"results/pinnacle_burgers_architecture_grid_holdout.png",dpi=180);plt.close(fig)
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
