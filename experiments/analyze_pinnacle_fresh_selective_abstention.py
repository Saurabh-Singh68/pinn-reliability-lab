"""Fixed-coverage selective abstention evaluation; no score thresholds are fit."""
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np,torch
from scipy.stats import wilcoxon
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'benchmark/PINNacle'),str(ROOT/'experiments')]
import deepxde as dde
from src.pde.burgers import Burgers1D
from analyze_pinnacle_burgers_maps import solve_map
COV=(.90,.75,.50); SEEDS=range(111,126)
def rmse(x): return float(np.sqrt(np.mean(np.square(x))))
def main():
 torch.set_num_threads(1);dde.config.set_default_float('float32');pde=Burgers1D();ref=pde.ref_data;xs=np.unique(ref[:,0]);ts=np.unique(ref[:,1]);nx,nt=len(xs),len(ts);truth=ref[:,2].reshape(nx,nt);rows=[]
 for seed in SEEDS:
  matches=[p for p in Path('runs').glob(f'*-research_1000_seed{seed}') if (p/'0-0/1000.pt').exists()];assert len(matches)==1,(seed,matches)
  ck=matches[0]/'0-0/1000.pt';digest=hashlib.sha256(ck.read_bytes()).hexdigest();net=dde.nn.FNN([2,20,20,1],'tanh','Glorot normal').float();model=pde.create_model(net);model.compile('adam',lr=1e-3);model.restore(str(ck),verbose=0);net.eval()
  z=torch.tensor(ref[:,:2],dtype=torch.float32,requires_grad=True);out=net(z);g=torch.autograd.grad(out.sum(),z,create_graph=True)[0];ux,ut=g[:,0],g[:,1];uxx=torch.autograd.grad(ux.sum(),z)[0][:,0];nu=.01/np.pi;r=(ut+out[:,0]*ux-nu*uxx).detach().numpy().reshape(nx,nt);u=out[:,0].detach().numpy().reshape(nx,nt);e=(truth-u)[1:-1,1:];full=rmse(e);init=np.sin(-np.pi*xs)-u[:,0];bc=(-u[0,:],-u[-1,:])
  c0=solve_map(xs,ts,u,r,np.zeros(nx),(np.zeros(nt),np.zeros(nt)),nu)[1:-1,1:];cb=solve_map(xs,ts,u,r,init,bc,nu)[1:-1,1:];scores={'residual':np.abs(r[1:-1,1:]),'zero_constraint':np.abs(c0),'boundary_aware':np.abs(cb)}
  for cov in COV:
   k=int(round((1-cov)*e.size));flaterr=e.ravel();
   for method,score in scores.items():
    order=np.argsort(score.ravel(),kind='stable');reject=np.zeros(flaterr.size,dtype=bool);reject[order[-k:]]=True;accept=~reject
    rows.append({'seed':seed,'checkpoint_sha256':digest,'coverage':cov,'method':method,'accepted_rmse':rmse(flaterr[accept]),'accepted_rmse_ratio_full':rmse(flaterr[accept])/full,'rejected_mean_abs_error':float(np.mean(np.abs(flaterr[reject]))),'fraction_squared_error_removed':float(np.sum(flaterr[reject]**2)/np.sum(flaterr**2)),'rejected_fraction':float(reject.mean()),'n_cells':int(e.size)})
   order=np.argsort(np.abs(flaterr),kind='stable');reject=np.zeros(flaterr.size,dtype=bool);reject[order[-k:]]=True;accept=~reject
   rows.append({'seed':seed,'checkpoint_sha256':digest,'coverage':cov,'method':'oracle_upper_bound','accepted_rmse':rmse(flaterr[accept]),'accepted_rmse_ratio_full':rmse(flaterr[accept])/full,'rejected_mean_abs_error':float(np.mean(np.abs(flaterr[reject]))),'fraction_squared_error_removed':float(np.sum(flaterr[reject]**2)/np.sum(flaterr**2)),'rejected_fraction':float(reject.mean()),'n_cells':int(e.size)})
   rows.append({'seed':seed,'checkpoint_sha256':digest,'coverage':cov,'method':'random_expected','accepted_rmse':full,'accepted_rmse_ratio_full':1.0,'rejected_mean_abs_error':None,'fraction_squared_error_removed':1-cov,'rejected_fraction':1-cov,'n_cells':int(e.size)})
 summaries=[];rng=np.random.default_rng(22022)
 for cov in COV:
  by={m:{r['seed']:r for r in rows if r['coverage']==cov and r['method']==m} for m in ('residual','zero_constraint','boundary_aware','oracle_upper_bound','random_expected')};s={'coverage':cov,'methods':{m:{'mean_accepted_rmse_ratio_full':float(np.mean([q['accepted_rmse_ratio_full'] for q in d.values()])),'sd':float(np.std([q['accepted_rmse_ratio_full'] for q in d.values()],ddof=1))} for m,d in by.items()}}
  for base in ('residual','zero_constraint'):
   diff=np.array([by['boundary_aware'][seed]['accepted_rmse_ratio_full']-by[base][seed]['accepted_rmse_ratio_full'] for seed in SEEDS]);boot=np.mean(rng.choice(diff,size=(20000,len(diff)),replace=True),axis=1);s['boundary_aware_minus_'+base]={'mean_paired_difference':float(diff.mean()),'paired_bootstrap_95_ci':np.quantile(boot,[.025,.975]).tolist(),'exact_one_sided_wilcoxon_p':float(wilcoxon(diff,alternative='less',method='exact').pvalue),'n_seeds':len(diff)}
  summaries.append(s)
 tests=[(s['coverage'],b,s['boundary_aware_minus_'+b]['exact_one_sided_wilcoxon_p']) for s in summaries for b in ('residual','zero_constraint')];idx=sorted(range(len(tests)),key=lambda i:tests[i][2]);adj={};run=0
 for rank,i in enumerate(idx):run=max(run,min(1,(len(tests)-rank)*tests[i][2]));adj[i]=run
 for i,(cov,b,pv) in enumerate(tests):next(s for s in summaries if s['coverage']==cov)['boundary_aware_minus_'+b]['holm_adjusted_p']=adj[i]
 data={'experiment':'E025 fresh-seed fixed-coverage selective abstention replication','seeds':list(SEEDS),'source':'PINNacle COMSOL Burgers1D; fresh PINNacle 20x2 checkpoints seeds 111-125, independent seed replication of E022 protocol','coverage_levels':COV,'policy':'Reject cells with highest method score at each fixed coverage; no threshold fitted. Oracle is unattainable score upper bound; random_expected is analytic squared-risk baseline.','primary_metric':'accepted-cell RMSE / full-domain RMSE, paired across independent model seeds','summaries':summaries,'records':rows,'limitations':'One PDE/reference/architecture and reused holdout; grid cells cluster within only 15 independent seeds; simulated abstention is not deployment or cost validation.'}
 base=ROOT/'results/pinnacle_burgers_selective_abstention_fresh';base.with_suffix('.json').write_text(json.dumps(data,indent=2),encoding='utf8')
 with base.with_suffix('.csv').open('w',newline='',encoding='utf8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 # Dependency-free SVG, population mean across seed-level selective risks.
 W,H,L,R,T,B=760,450,85,30,55,70;pw=W-L-R;ph=H-T-B;ymax=1.05
 def xy(i,y):return L+i*pw/(len(COV)-1),T+ph*(1-y/ymax)
 series=[]
 for m,col,label in [('boundary_aware','#1769aa','Boundary-aware defect'),('residual','#d1495b','Raw residual'),('zero_constraint','#5b8e7d','Zero-constraint defect'),('oracle_upper_bound','#333333','Oracle upper bound')]:
  vals=[s['methods'][m]['mean_accepted_rmse_ratio_full'] for s in summaries];pts=' '.join(f'{x:.1f},{y:.1f}' for x,y in (xy(i,v) for i,v in enumerate(vals)));series.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="3"/><text x="{W-240}" y="{T+18*len(series)}" fill="{col}" font-size="13">{label}</text>')
 labels=''.join(f'<text x="{xy(i,0)[0]}" y="{H-B+25}" text-anchor="middle">{c:.0%}</text>' for i,c in enumerate(COV));series_text=''.join(series)
 svg=f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="100%" height="100%" fill="white"/><text x="{W/2}" y="24" text-anchor="middle" font-size="18">Selective abstention: accepted-cell RMSE ratio (15 seeds)</text><path d="M{L} {T}V{H-B}H{W-R}" stroke="#333" fill="none"/>{series_text}{labels}<text x="{W/2}" y="{H-18}" text-anchor="middle">Coverage retained (higher means fewer cells rejected)</text><text transform="translate(20 {H/2}) rotate(-90)" text-anchor="middle">Accepted RMSE / full-domain RMSE</text></svg>'
 base.with_suffix('.svg').write_text(svg,encoding='utf8');print(json.dumps({'experiment':data['experiment'],'summaries':summaries},indent=2))
if __name__=='__main__':main()
