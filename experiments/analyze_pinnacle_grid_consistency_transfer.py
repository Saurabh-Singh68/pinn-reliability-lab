"""Architecture-specific grid-consistency control on E013's locked 20x2 holdout."""
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np,torch
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'benchmark/PINNacle'));sys.path.insert(0,str(ROOT/'experiments'))
import deepxde as dde
from src.pde.burgers import Burgers1D
from diagnose_pinnacle_architecture_instability import solve

def evaluate(net,x0,t0,sx,st):
 xs=np.linspace(x0[0],x0[-1],(len(x0)-1)*sx+1);ts=np.linspace(t0[0],t0[-1],(len(t0)-1)*st+1);X,T=np.meshgrid(xs,ts,indexing='ij');points=np.column_stack((X.ravel(),T.ravel()));z=torch.tensor(points,dtype=torch.float32,requires_grad=True);out=net(z);g=torch.autograd.grad(out.sum(),z,create_graph=True)[0];ux,ut=g[:,0],g[:,1];uxx=torch.autograd.grad(ux.sum(),z)[0][:,0];u=out[:,0].detach().numpy().reshape(len(xs),len(ts));r=(ut+out[:,0]*ux-(.01/np.pi)*uxx).detach().numpy().reshape(len(xs),len(ts));init=np.sin(-np.pi*xs)-u[:,0];bc=(-u[0,:],-u[-1,:]);c,_=solve(xs,ts,u,r,init,bc);return xs,ts,u,c

def main():
 dde.config.set_default_float('float32');pde=Burgers1D();ref=pde.ref_data;x0=np.unique(ref[:,0]);t0=np.unique(ref[:,1]);truth=ref[:,2].reshape(len(x0),len(t0));rows=[]
 for seed in range(56,71):
  runs=[p for p in Path('runs').glob(f'*-research_1000_seed{seed}') if (p/'0-0/1000.pt').exists()];assert len(runs)==1,(seed,runs);ck=runs[0]/'0-0/1000.pt';net=dde.nn.FNN([2,20,20,1],'tanh','Glorot normal').float();model=pde.create_model(net);model.compile('adam',lr=1e-3);model.restore(str(ck),verbose=0);net.eval();xc,tc,uc,cc=evaluate(net,x0,t0,1,1);xf,tf,uf,cf=evaluate(net,x0,t0,2,2);interp=RegularGridInterpolator((xf,tf),cf);X,T=np.meshgrid(xc,tc,indexing='ij');cf0=interp(np.column_stack((X.ravel(),T.ravel()))).reshape(cc.shape);i=np.arange(1,len(x0)-1);j=np.arange(1,len(t0));err=truth[1:-1,1:]-uc[np.ix_(i,j)];c0=cc[np.ix_(i,j)];c1=cf0[np.ix_(i,j)];norm=np.linalg.norm(err);k=int(np.ceil(err.size*.1));top=set(np.argpartition(np.abs(err).ravel(),-k)[-k:]);row={'seed':seed,'checkpoint_sha256':hashlib.sha256(ck.read_bytes()).hexdigest(),'grid_disagreement_relative':float(np.linalg.norm(c0-c1)/max(np.linalg.norm(c1),1e-12)),'coarse_norm_ratio':float(np.linalg.norm(c0)/norm),'fine_norm_ratio':float(np.linalg.norm(c1)/norm),'coarse_spearman':float(spearmanr(np.abs(err).ravel(),np.abs(c0).ravel()).statistic),'fine_spearman':float(spearmanr(np.abs(err).ravel(),np.abs(c1).ravel()).statistic),'coarse_map_relative_l2_error':float(np.linalg.norm(np.abs(c0)-np.abs(err))/norm),'fine_map_relative_l2_error':float(np.linalg.norm(np.abs(c1)-np.abs(err))/norm)}
  for key,c in (('coarse_top_decile_recall',c0),('fine_top_decile_recall',c1)):
   pred=set(np.argpartition(np.abs(c).ravel(),-k)[-k:]);row[key]=len(top&pred)/k
  rows.append(row)
 summary={'experiment':'E020 cross-architecture grid-consistency control','seeds':list(range(56,71)),'architecture':'PINNacle Burgers1D 20x2, 1000 steps, E013 locked holdout','grids':[[101,11],[201,21]],'records':rows,'purpose':'estimate false-alarm behavior of coarse/fine disagreement after E019 selected 100x5 models','status':'descriptive; no threshold fitted or significance claim'}
 (ROOT/'results/pinnacle_burgers_grid_consistency_20x2_holdout.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
 with (ROOT/'results/pinnacle_burgers_grid_consistency_20x2_holdout.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(json.dumps({'experiment':summary['experiment'],'n':len(rows),'grid_disagreement_relative_mean':float(np.mean([r['grid_disagreement_relative'] for r in rows])),'grid_disagreement_relative_median':float(np.median([r['grid_disagreement_relative'] for r in rows])),'coarse_norm_ratio_median':float(np.median([r['coarse_norm_ratio'] for r in rows])),'fine_norm_ratio_median':float(np.median([r['fine_norm_ratio'] for r in rows])),'coarse_fine_rank_direction_changes':int(sum((r['fine_spearman']-r['coarse_spearman'])<0 for r in rows)),'per_seed':rows},indent=2))
if __name__=='__main__':main()
