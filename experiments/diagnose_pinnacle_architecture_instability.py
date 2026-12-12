"""Post-hoc decomposition of the E015 boundary-aware correction blow-up."""
from pathlib import Path
import json,hashlib,sys
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'benchmark/PINNacle'))
import deepxde as dde
from src.pde.burgers import Burgers1D
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.stats import spearmanr

def solve(xs,ts,u,r,initial,boundary):
 nx,nt=u.shape;dx=xs[1]-xs[0];dt=ts[1]-ts[0];nu=.01/np.pi;c=np.zeros_like(u);c[:,0]=initial;c[0,:]=boundary[0];c[-1,:]=boundary[1];n=nx-2;i=np.arange(1,nx-1);conds=[]
 for k in range(1,nt):
  adv=u[i,k];ux=np.gradient(u[:,k],dx,edge_order=2)[i];lo=-adv/(2*dx)-nu/dx**2;di=1/dt+ux+2*nu/dx**2;hi=adv/(2*dx)-nu/dx**2
  A=diags([lo[1:],di,hi[:-1]],[-1,0,1],shape=(n,n),format='csc');conds.append(float(np.linalg.cond(A.toarray())));rhs=-r[i,k]+c[i,k-1]/dt;rhs[0]-=lo[0]*c[0,k];rhs[-1]-=hi[-1]*c[-1,k];c[i,k]=spsolve(A,rhs)
 return c,conds

def main():
 dde.config.set_default_float('float32');pde=Burgers1D();ref=pde.ref_data;xs0=np.unique(ref[:,0]);ts0=np.unique(ref[:,1]);truth0=ref[:,2].reshape(len(xs0),len(ts0));nu=.01/np.pi
 runs=[p for p in Path('runs').glob('*-research_arch100x5_seed71_threads1') if (p/'0-0/1000.pt').exists()];assert len(runs)==1,runs;ck=runs[0]/'0-0/1000.pt'
 net=dde.nn.FNN([2]+[100]*5+[1],'tanh','Glorot normal').float();m=pde.create_model(net);m.compile('adam',lr=1e-3);m.restore(str(ck),verbose=0);net.eval();grids=[]
 for sx,st in ((1,1),(2,2),(2,4),(4,4)):
  xs=np.linspace(xs0[0],xs0[-1],(len(xs0)-1)*sx+1);ts=np.linspace(ts0[0],ts0[-1],(len(ts0)-1)*st+1);X,T=np.meshgrid(xs,ts,indexing='ij');pts=np.column_stack((X.ravel(),T.ravel()));z=torch.tensor(pts,dtype=torch.float32,requires_grad=True);out=net(z);g=torch.autograd.grad(out.sum(),z,create_graph=True)[0];ux,ut=g[:,0],g[:,1];uxx=torch.autograd.grad(ux.sum(),z)[0][:,0];u=out[:,0].detach().numpy().reshape(len(xs),len(ts));r=(ut+out[:,0]*ux-nu*uxx).detach().numpy().reshape(len(xs),len(ts));init=np.sin(-np.pi*xs)-u[:,0];bc=(-u[0,:],-u[-1,:]);zx=np.zeros(len(xs));zt=np.zeros(len(ts))
  cr,_=solve(xs,ts,u,r,zx,(zt,zt));ci,_=solve(xs,ts,u,np.zeros_like(r),init,(zt,zt));cb,_=solve(xs,ts,u,np.zeros_like(r),zx,bc);cf,conds=solve(xs,ts,u,r,init,bc);assert np.allclose(cf,cr+ci+cb,rtol=2e-4,atol=2e-3)
  ii=np.arange(1,len(xs0)-1)*sx;jj=np.arange(1,len(ts0))*st;err=truth0[1:-1,1:]-u[np.ix_(ii,jj)];est=cf[np.ix_(ii,jj)];k=int(np.ceil(err.size*.1));ids=np.argpartition(np.abs(err).ravel(),-k)[-k:];pred=np.argpartition(np.abs(est).ravel(),-k)[-k:]
  grids.append({'space_factor':sx,'time_factor':st,'dx':float(xs[1]-xs[0]),'dt':float(ts[1]-ts[0]),'relative_l2_error':float(np.linalg.norm(err)/np.linalg.norm(truth0[1:-1,1:])),'residual_rms':float(np.sqrt(np.mean(r[1:-1,1:]**2))),'boundary_aware_spearman':float(spearmanr(np.abs(err).ravel(),np.abs(est).ravel()).statistic),'top_decile_recall':float(len(set(ids)&set(pred))/k),'full_correction_norm_ratio':float(np.linalg.norm(est)/np.linalg.norm(err)),'residual_only_norm':float(np.linalg.norm(cr[np.ix_(ii,jj)])),'initial_mismatch_only_norm':float(np.linalg.norm(ci[np.ix_(ii,jj)])),'boundary_mismatch_only_norm':float(np.linalg.norm(cb[np.ix_(ii,jj)])),'initial_mismatch_norm':float(np.linalg.norm(init)),'boundary_mismatch_rms':float(np.sqrt((np.mean(bc[0]**2)+np.mean(bc[1]**2))/2)),'max_local_matrix_condition':max(conds),'median_local_matrix_condition':float(np.median(conds)),'checkpoint_sha256':hashlib.sha256(ck.read_bytes()).hexdigest()})
 summary={'experiment':'E017 post-hoc failure decomposition for E015 seed 71','independent_samples':0,'seeds':[71],'purpose':'diagnose the default 100x5 Burgers correction blow-up; no model tuning or new inferential claim','meshes':grids,'warning':'Repeated discretizations of the same fixed model; no statistical inference.'};(ROOT/'results/pinnacle_burgers_architecture_diagnosis.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
