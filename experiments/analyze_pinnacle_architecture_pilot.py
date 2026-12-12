from pathlib import Path
import csv, hashlib, json, sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'benchmark/PINNacle'))
import deepxde as dde
from src.pde.burgers import Burgers1D
from scipy.stats import spearmanr
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

def solve(xs,ts,u,r,initial,boundary,nu):
 nx,nt=u.shape; dx=xs[1]-xs[0]; dt=ts[1]-ts[0]; c=np.zeros_like(u); c[:,0]=initial; c[0,:]=boundary[0]; c[-1,:]=boundary[1]; n=nx-2; i=np.arange(1,nx-1)
 for k in range(1,nt):
  adv=u[i,k]; ux=np.gradient(u[:,k],dx,edge_order=2)[i]
  lo=-adv/(2*dx)-nu/dx**2; di=1/dt+ux+2*nu/dx**2; hi=adv/(2*dx)-nu/dx**2
  A=diags([lo[1:],di,hi[:-1]],[-1,0,1],shape=(n,n),format='csc'); rhs=-r[i,k]+c[i,k-1]/dt
  rhs[0]-=lo[0]*c[0,k]; rhs[-1]-=hi[-1]*c[-1,k]; c[i,k]=spsolve(A,rhs)
 return c

def main():
 runs=[r for r in Path('runs').glob('*-research_arch100x5_seed71_threads1') if (r/'0-0/1000.pt').exists()]; assert len(runs)==1,runs; ckpt=runs[0]/'0-0/1000.pt'
 dde.config.set_default_float('float32'); pde=Burgers1D(); ref=pde.ref_data; xs=np.unique(ref[:,0]); ts=np.unique(ref[:,1]); nx,nt=len(xs),len(ts); truth=ref[:,2].reshape(nx,nt)
 net=dde.nn.FNN([2]+[100]*5+[1],'tanh','Glorot normal').float(); model=pde.create_model(net); model.compile('adam',lr=1e-3); model.restore(str(ckpt),verbose=0); net.eval()
 z=torch.tensor(ref[:,:2],dtype=torch.float32,requires_grad=True); pred=net(z); g=torch.autograd.grad(pred.sum(),z,create_graph=True)[0]; ux,ut=g[:,0],g[:,1]; uxx=torch.autograd.grad(ux.sum(),z)[0][:,0]
 u=pred[:,0].detach().numpy().reshape(nx,nt); res=(ut+pred[:,0]*ux-(.01/np.pi)*uxx).detach().numpy().reshape(nx,nt); err=truth-u; nu=.01/np.pi
 init=np.sin(-np.pi*xs)-u[:,0]; b0=-u[0,:]; b1=-u[-1,:]
 c0=solve(xs,ts,u,res,np.zeros(nx),np.zeros(nt),nu); cb=solve(xs,ts,u,res,init,(b0,b1),nu)
 y=np.abs(err[1:-1,1:]).ravel(); rows=[]
 for method,s in [('residual',np.abs(res[1:-1,1:])),('linearized_zero_constraint',np.abs(c0[1:-1,1:])),('linearized_boundary_aware',np.abs(cb[1:-1,1:]))]:
  k=int(np.ceil(y.size*.1)); actual=set(np.argpartition(y,-k)[-k:]); guessed=set(np.argpartition(s.ravel(),-k)[-k:]); corr=c0[1:-1,1:] if method=='linearized_zero_constraint' else cb[1:-1,1:]
  rows.append({'seed':71,'architecture':'100x5 tanh','steps':1000,'checkpoint_sha256':hashlib.sha256(ckpt.read_bytes()).hexdigest(),'method':method,'spearman_abs_error':float(spearmanr(y,s.ravel()).statistic),'top_decile_recall':len(actual&guessed)/k,'correction_norm_ratio':None if method=='residual' else float(np.linalg.norm(corr)/np.linalg.norm(err[1:-1,1:])),'relative_l2_error':float(np.linalg.norm(err[1:-1,1:])/np.linalg.norm(truth[1:-1,1:]))})
 summary={'experiment':'E015 exploratory architecture transfer','benchmark_commit':'6f8d69c9c84c41d19644e4ceebdc64c4a11d3adf','seeds':[71],'architecture':'100x5 tanh','training':'vanilla PINN Adam, 1,000 steps, CPU, 1 thread','training_wall_seconds':566.602616,'data':'PINNacle bundled COMSOL Burgers1D reference; reference used only for post-fit scoring','grid_shape':[nx,nt],'records':rows,'inference':'No inferential test: one model seed; descriptive estimator comparison only. Not a reproduction of the 20,000-step benchmark default.','limitation':'Full 20,000-step training extrapolates to roughly 3.15 hours per seed at the observed mean rate, before analysis. Multi-seed default-budget study is not practical on this CPU.'}
 (ROOT/'results/pinnacle_burgers_architecture_pilot.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
 with (ROOT/'results/pinnacle_burgers_architecture_pilot.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
