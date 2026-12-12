"""Score PINNacle's analytical Poisson1D case with residual and defect-map baselines.
Run from benchmark/PINNacle with its project-local Python 3.9 environment.
"""
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np,torch
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.stats import spearmanr,wilcoxon
ROOT=Path(__file__).resolve().parents[1]
import sys; sys.path.insert(0,str(ROOT/'benchmark/PINNacle'))
import deepxde as dde
from src.pde.poisson import Poisson1D

def main():
 p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,required=True);p.add_argument('--split',required=True);a=p.parse_args();
 xs=np.linspace(0,2*np.pi,401); dx=xs[1]-xs[0]; truth=np.sin(xs); rows=[]; by={}
 dde.config.set_default_float('float32'); problem=Poisson1D()
 for seed in a.seeds:
  runs=[r for r in Path('runs').glob(f'*-research_poisson_1000_seed{seed}') if (r/'0-0/1000.pt').exists()];assert len(runs)==1,(seed,runs);ckpt=runs[0]/'0-0/1000.pt'
  net=dde.nn.FNN([1,20,20,1],'tanh','Glorot normal').float();model=problem.create_model(net);model.compile('adam',lr=1e-3);model.restore(str(ckpt),verbose=0);net.eval()
  z=torch.tensor(xs[:,None],dtype=torch.float32,requires_grad=True); u=net(z); ux=torch.autograd.grad(u.sum(),z,create_graph=True)[0]; uxx=torch.autograd.grad(ux.sum(),z)[0][:,0]; pred=u[:,0].detach().numpy();res=(uxx.detach().numpy()+np.sin(xs));err=truth-pred
  n=len(xs)-2; A=diags([np.ones(n-1),-2*np.ones(n),np.ones(n-1)],[-1,0,1],format='csc')/dx**2
  c0=np.zeros(len(xs));cb=np.zeros(len(xs));
  c0[1:-1]=spsolve(A,-res[1:-1]); rhs=-res[1:-1].copy(); cb[0]=-pred[0];cb[-1]=-pred[-1];rhs[0]-=cb[0]/dx**2;rhs[-1]-=cb[-1]/dx**2;cb[1:-1]=spsolve(A,rhs)
  y=np.abs(err[1:-1]); scores={'residual':np.abs(res[1:-1]),'linearized_zero_constraint':np.abs(c0[1:-1]),'linearized_boundary_aware':np.abs(cb[1:-1])};k=int(np.ceil(len(y)*.1));top=set(np.argpartition(y,-k)[-k:]);
  by[seed]={}
  for method,score in scores.items():
   predtop=set(np.argpartition(score,-k)[-k:]);corr=c0 if method=='linearized_zero_constraint' else cb
   row={'seed':seed,'split':a.split,'checkpoint_sha256':hashlib.sha256(ckpt.read_bytes()).hexdigest(),'method':method,'spearman_abs_error':float(spearmanr(y,score).statistic),'top_decile_recall':len(top&predtop)/k,'correction_norm_ratio':None if method=='residual' else float(np.linalg.norm(corr[1:-1])/np.linalg.norm(err[1:-1])),'relative_l2_error':float(np.linalg.norm(err[1:-1])/np.linalg.norm(truth[1:-1]))}
   rows.append(row);by[seed][method]=row
 summary={'experiment':'E016 cross-equation mechanism test','benchmark_commit':'6f8d69c9c84c41d19644e4ceebdc64c4a11d3adf','case':'PINNacle Poisson1D, u_xx + sin(x)=0 on [0,2pi], exact solution sin(x)','training':'official PINNacle Poisson1D class; 20x2 tanh, Adam, 1,000 steps; interior exact solution never used in training','split':a.split,'seeds':a.seeds,'grid_points':len(xs),'score_domain':'interior grid points only','records':rows,'method':'central finite-difference solve c_xx=-F(uhat), with either zero or known endpoint mismatch'}
 if len(a.seeds)>1:
  rng=np.random.default_rng(20261212);tests=[]
  for base in ('residual','linearized_zero_constraint'):
   d=np.array([by[s]['linearized_boundary_aware']['spearman_abs_error']-by[s][base]['spearman_abs_error'] for s in a.seeds]);boot=np.mean(rng.choice(d,size=(10000,len(d)),replace=True),axis=1);pv=float(wilcoxon(d,alternative='greater',method='exact').pvalue);tests.append((base,pv));summary['boundary_aware_minus_'+base]={'mean_paired_spearman_difference':float(d.mean()),'paired_bootstrap_95_ci':np.quantile(boot,[.025,.975]).tolist(),'wilcoxon_one_sided_p':pv,'wins':int(np.sum(d>0)),'n_seeds':len(d)}
  ordered=sorted(tests,key=lambda x:x[1]);adj={};running=0.
  for i,(name,pv) in enumerate(ordered):running=max(running,min(1.,(len(ordered)-i)*pv));adj[name]=running
  for n,pv in adj.items():summary['boundary_aware_minus_'+n]['wilcoxon_holm_adjusted_p']=pv
  for m in ('residual','linearized_zero_constraint','linearized_boundary_aware'):
   vals=np.array([by[s][m]['spearman_abs_error'] for s in a.seeds]);boot=np.mean(rng.choice(vals,size=(10000,len(vals)),replace=True),axis=1);summary[m+'_spearman']={'mean':float(vals.mean()),'sd':float(vals.std(ddof=1)),'bootstrap_95_ci':np.quantile(boot,[.025,.975]).tolist()}
 out=f'pinnacle_poisson1d_{a.split}';(ROOT/f'results/{out}.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
 with (ROOT/f'results/{out}.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
