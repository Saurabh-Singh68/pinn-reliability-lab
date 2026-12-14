"""Explore whether cross-grid correction disagreement flags an under-resolved map."""
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np,torch
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'benchmark/PINNacle'));sys.path.insert(0,str(ROOT/'experiments'))
import deepxde as dde
from src.pde.burgers import Burgers1D
from diagnose_pinnacle_architecture_instability import solve

def evaluate(net,xs0,ts0,sx,st):
 xs=np.linspace(xs0[0],xs0[-1],(len(xs0)-1)*sx+1);ts=np.linspace(ts0[0],ts0[-1],(len(ts0)-1)*st+1);X,T=np.meshgrid(xs,ts,indexing='ij');pts=np.column_stack((X.ravel(),T.ravel()));z=torch.tensor(pts,dtype=torch.float32,requires_grad=True);out=net(z);g=torch.autograd.grad(out.sum(),z,create_graph=True)[0];ux,ut=g[:,0],g[:,1];uxx=torch.autograd.grad(ux.sum(),z)[0][:,0];u=out[:,0].detach().numpy().reshape(len(xs),len(ts));res=(ut+out[:,0]*ux-(.01/np.pi)*uxx).detach().numpy().reshape(len(xs),len(ts));init=np.sin(-np.pi*xs)-u[:,0];bc=(-u[0,:],-u[-1,:]);c,_=solve(xs,ts,u,res,init,bc);return xs,ts,u,res,c

def main():
 dde.config.set_default_float('float32');pde=Burgers1D();ref=pde.ref_data;xs0=np.unique(ref[:,0]);ts0=np.unique(ref[:,1]);truth=ref[:,2].reshape(len(xs0),len(ts0));records=[];coarse_mesh=(1,1);fine_mesh=(2,2)
 for seed in (71,72,73,74):
  runs=[p for p in Path('runs').glob(f'*-research_arch100x5_seed{seed}_threads1') if (p/'0-0/1000.pt').exists()];assert len(runs)==1,(seed,runs);ck=runs[0]/'0-0/1000.pt';net=dde.nn.FNN([2]+[100]*5+[1],'tanh','Glorot normal').float();model=pde.create_model(net);model.compile('adam',lr=1e-3);model.restore(str(ck),verbose=0);net.eval()
  xc,tc,uc,rc,cc=evaluate(net,xs0,ts0,*coarse_mesh);xf,tf,uf,rf,cf=evaluate(net,xs0,ts0,*fine_mesh);interp=RegularGridInterpolator((xf,tf),cf,bounds_error=True);Xc,Tc=np.meshgrid(xc,tc,indexing='ij');cf_on_coarse=interp(np.column_stack((Xc.ravel(),Tc.ravel()))).reshape(cc.shape);ic=np.arange(1,len(xs0)-1);jc=np.arange(1,len(ts0));err=truth[1:-1,1:]-uc[np.ix_(ic,jc)];coarse=cc[np.ix_(ic,jc)];fine=cf_on_coarse[np.ix_(ic,jc)];actual=np.linalg.norm(err);disc=np.linalg.norm(coarse-fine)/max(np.linalg.norm(fine),1e-12);k=int(np.ceil(err.size*.1));true_top=set(np.argpartition(np.abs(err).ravel(),-k)[-k:]);rec={'seed':seed,'checkpoint_sha256':hashlib.sha256(ck.read_bytes()).hexdigest(),'relative_l2_error':float(actual/np.linalg.norm(truth[1:-1,1:])),'coarse_fine_relative_map_disagreement':float(disc),'coarse_correction_norm_ratio':float(np.linalg.norm(coarse)/actual),'fine_correction_norm_ratio':float(np.linalg.norm(fine)/actual),'coarse_spearman':float(spearmanr(np.abs(err).ravel(),np.abs(coarse).ravel()).statistic),'fine_spearman':float(spearmanr(np.abs(err).ravel(),np.abs(fine).ravel()).statistic),'coarse_map_relative_l2_error':float(np.linalg.norm(np.abs(coarse)-np.abs(err))/actual),'fine_map_relative_l2_error':float(np.linalg.norm(np.abs(fine)-np.abs(err))/actual)}
  for key,sc in (('coarse_top_decile_recall',coarse),('fine_top_decile_recall',fine)):
   top=set(np.argpartition(np.abs(sc).ravel(),-k)[-k:]);rec[key]=len(true_top&top)/k
  records.append(rec)
 summary={'experiment':'E019 grid-consistency reliability indicator pilot','seeds':[r['seed'] for r in records],'grids':{'coarse':[101,11],'fine':[201,21]},'design':'post-hoc same-network two-grid comparisons; no new training; seed 71 development context, seeds 72-74 fresh checks; no threshold chosen','records':records,'limitations':'Only four seeds from one equation and one architecture. Grid disagreement is a descriptive consistency diagnostic; no calibrated threshold, specificity, decision utility, or novelty claim.'}
 (ROOT/'results/pinnacle_burgers_grid_consistency.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
 with (ROOT/'results/pinnacle_burgers_grid_consistency.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
