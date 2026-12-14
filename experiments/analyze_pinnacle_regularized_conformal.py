"""Nested-development score-floor selection, conformal calibration, fresh-seed test."""
from pathlib import Path
import csv,hashlib,json,sys,math
import numpy as np,torch
from scipy.stats import beta,wilcoxon
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'benchmark/PINNacle'),str(ROOT/'experiments')]
import deepxde as dde
from src.pde.burgers import Burgers1D
from analyze_pinnacle_burgers_maps import solve_map
SELECT=range(41,56);CAL=range(56,71);TEST=range(96,111);ALPHAS=(.10,.25);RHOS=(.01,.03,.1,.2,.5,1.0)
def get(seed,pde,xs,ts,truth):
 matches=[p for p in Path('runs').glob(f'*-research_1000_seed{seed}') if (p/'0-0/1000.pt').exists()];assert len(matches)==1,(seed,matches);ck=matches[0]/'0-0/1000.pt';h=hashlib.sha256(ck.read_bytes()).hexdigest();net=dde.nn.FNN([2,20,20,1],'tanh','Glorot normal').float();model=pde.create_model(net);model.compile('adam',lr=1e-3);model.restore(str(ck),verbose=0);net.eval();ref=pde.ref_data;z=torch.tensor(ref[:,:2],dtype=torch.float32,requires_grad=True);out=net(z);g=torch.autograd.grad(out.sum(),z,create_graph=True)[0];ux,ut=g[:,0],g[:,1];uxx=torch.autograd.grad(ux.sum(),z)[0][:,0];nu=.01/np.pi;r=(ut+out[:,0]*ux-nu*uxx).detach().numpy().reshape(len(xs),len(ts));u=out[:,0].detach().numpy().reshape(len(xs),len(ts));e=(truth-u)[1:-1,1:];initial=np.sin(-np.pi*xs)-u[:,0];bc=(-u[0,:],-u[-1,:]);c0=solve_map(xs,ts,u,r,np.zeros(len(xs)),(np.zeros(len(ts)),np.zeros(len(ts))),nu)[1:-1,1:];cb=solve_map(xs,ts,u,r,initial,bc,nu)[1:-1,1:];return {'hash':h,'error':e,'truth_rms':float(np.sqrt(np.mean(truth[1:-1,1:]**2))),'scores':{'global_constant':np.ones_like(e),'residual':np.abs(r[1:-1,1:]),'zero_constraint':np.abs(c0),'boundary_aware':np.abs(cb)}}
def floored(s,rho):return np.maximum(s,rho*max(float(np.sqrt(np.mean(s*s))),1e-30))
def qidx(n,a):return math.ceil((n+1)*(1-a))
def quantile(v,a):return float(np.sort(v)[qidx(len(v),a)-1])
def cp(k,n,a=.05):
 if k==0:return [0.,float(beta.ppf(1-a/2,1,n))]
 if k==n:return [float(beta.ppf(a/2,n,1)),1.]
 return [float(beta.ppf(a/2,k,n-k+1)),float(beta.ppf(1-a/2,k+1,n-k))]
def main():
 torch.set_num_threads(1);dde.config.set_default_float('float32');pde=Burgers1D();ref=pde.ref_data;xs=np.unique(ref[:,0]);ts=np.unique(ref[:,1]);truth=ref[:,2].reshape(len(xs),len(ts));data={s:get(s,pde,xs,ts,truth) for s in list(SELECT)+list(CAL)+list(TEST)}
 # Select each local floor using leave-one-seed-out dev only. Require nominal CV coverage at both levels; minimize total normalized width.
 chosen={};cv_details={}
 for method in ('residual','zero_constraint','boundary_aware'):
  cand=[]
  for rho in RHOS:
   widths=[];covered={a:0 for a in ALPHAS}
   for held in SELECT:
    train=[s for s in SELECT if s!=held];te=data[held];sc_te=floored(te['scores'][method],rho);err=te['error']
    for a in ALPHAS:
     q=quantile([np.max(np.abs(data[s]['error'])/np.maximum(floored(data[s]['scores'][method],rho),1e-30)) for s in train],a);rad=q*sc_te;covered[a]+=int(np.all(np.abs(err)<=rad));widths.append(2*np.mean(rad)/te['truth_rms'])
   feasible=all(covered[a]>=math.ceil((1-a)*len(SELECT)) for a in ALPHAS);cand.append({'rho':rho,'mean_width_both_alphas':float(np.mean(widths)),'loo_covered':{str(a):covered[a] for a in ALPHAS},'feasible':feasible})
  feasible=[c for c in cand if c['feasible']];pick=min(feasible or cand,key=lambda x:x['mean_width_both_alphas']);chosen[method]=pick['rho'];cv_details[method]={'candidates':cand,'selected_rho':pick['rho'],'selection_rule':'minimum mean LOO width across alpha=.10,.25 subject to at least ceil((1-alpha)*15) of 15 LOO trajectories covered; if none feasible choose minimum width among candidates'}
 # Fit independent calibration multipliers on seeds 56-70, then test once on fresh seeds 96-110.
 methods=('global_constant','residual','zero_constraint','boundary_aware');rows=[];cal_q={};calibration_ratios={}
 for alpha in ALPHAS:
  for m in methods:
   rho=chosen.get(m);scores=[]
   for s in CAL:
    d=data[s];sc=d['scores'][m] if rho is None else floored(d['scores'][m],rho);scores.append(float(np.max(np.abs(d['error'])/np.maximum(sc,1e-30))))
   q=quantile(scores,alpha);cal_q[(alpha,m)]=q;calibration_ratios[f'{alpha}_{m}']=[{'seed':seed,'max_ratio':value} for seed,value in zip(CAL,scores)]
   for seed in TEST:
    d=data[seed];sc=d['scores'][m] if rho is None else floored(d['scores'][m],rho);radius=q*sc;covered=np.abs(d['error'])<=radius
    rows.append({'seed':seed,'checkpoint_sha256':d['hash'],'alpha':alpha,'nominal_simultaneous_coverage':1-alpha,'method':m,'selected_floor_rho':rho,'calibration_n':len(CAL),'calibration_order_statistic_1based':qidx(len(CAL),alpha),'calibration_multiplier':q,'trajectory_covered':bool(np.all(covered)),'cellwise_coverage':float(covered.mean()),'mean_interval_width':float(2*np.mean(radius)),'mean_width_normalized_by_truth_rms':float(2*np.mean(radius)/d['truth_rms']),'max_error_radius_ratio':float(np.max(np.abs(d['error'])/np.maximum(radius,1e-30)))})
 summaries=[]
 for alpha in ALPHAS:
  grp=[r for r in rows if r['alpha']==alpha];ss={'alpha':alpha,'nominal_simultaneous_coverage':1-alpha,'calibration_order_statistic_1based':qidx(len(CAL),alpha),'methods':{}}
  for m in methods:
   rr=[r for r in grp if r['method']==m];k=sum(r['trajectory_covered'] for r in rr);ss['methods'][m]={'selected_floor_rho':chosen.get(m),'calibration_multiplier':cal_q[(alpha,m)],'test_covered_seeds':k,'n_test_seeds':len(TEST),'empirical_simultaneous_coverage':k/len(TEST),'exact_binomial_95_ci':cp(k,len(TEST)),'mean_cellwise_coverage':float(np.mean([r['cellwise_coverage'] for r in rr])),'mean_width_normalized_by_truth_rms':float(np.mean([r['mean_width_normalized_by_truth_rms'] for r in rr]))}
  for m in ('residual','zero_constraint','boundary_aware'):
   dd=np.array([next(r['mean_width_normalized_by_truth_rms'] for r in grp if r['seed']==s and r['method']==m)-next(r['mean_width_normalized_by_truth_rms'] for r in grp if r['seed']==s and r['method']=='global_constant') for s in TEST]);boot=np.mean(np.random.default_rng(24024).choice(dd,size=(20000,len(dd)),replace=True),axis=1);ss['width_'+m+'_minus_global']={'mean_paired_difference':float(dd.mean()),'paired_bootstrap_95_ci':np.quantile(boot,[.025,.975]).tolist(),'exact_wilcoxon_two_sided_p':float(wilcoxon(dd,alternative='two-sided',method='exact').pvalue)}
  summaries.append(ss)
 tests=[(s['alpha'],m,s['width_'+m+'_minus_global']['exact_wilcoxon_two_sided_p']) for s in summaries for m in ('residual','zero_constraint','boundary_aware')];order=sorted(range(len(tests)),key=lambda i:tests[i][2]);adj={};prev=0
 for rank,i in enumerate(order):prev=max(prev,min(1,(len(tests)-rank)*tests[i][2]));adj[i]=prev
 for i,(a,m,pv) in enumerate(tests):next(s for s in summaries if s['alpha']==a)['width_'+m+'_minus_global']['holm_adjusted_p']=adj[i]
 out={'experiment':'E024 nested-selected regularized trajectory-conformal PINN bands','floor_selection_seeds':list(SELECT),'calibration_seeds':list(CAL),'test_seeds':list(TEST),'splits':'floor rho selected by leave-one-seed-out on 41-55; conformal multiplier fitted on 56-70; untouched new test models 96-110','benchmark':'PINNacle Burgers1D COMSOL reference, official 20x2 tanh, 1000 Adam steps; new test checkpoints trained fresh','floor_candidates':RHOS,'floor_definition':'max(abs(score map), rho * score-map RMS), rho selected per local score using development-only LOO; this keeps score positive without a pointwise zero denominator','conformal_rule':'trajectory nonconformity max cellwise absolute error / regularized scale; split conformal order statistic ceil((n+1)(1-alpha)); grid cells remain a single trajectory-level block','cv_floor_selection':cv_details,'calibration_multipliers':{f'{a}_{m}':q for (a,m),q in cal_q.items()},'calibration_max_ratios':calibration_ratios,'summaries':summaries,'records':rows,'limitations':'Only 15 fresh test seeds and one PDE/architecture; floor selection/cross-validation on prior development data, calibration set reused from earlier work but not used to tune rho, new test seeds untouched; exchangeability across independently seeded models is assumed. This is not a second-PDE replication or novelty claim.'}
 base=ROOT/'results/pinnacle_burgers_regularized_conformal';base.with_suffix('.json').write_text(json.dumps(out,indent=2),encoding='utf8')
 with base.with_suffix('.csv').open('w',newline='',encoding='utf8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 # Compact SVG comparison: local widths vs global at both nominal levels.
 W,H,L,R,T,B=800,470,90,25,55,80;method_list=methods;bw=34;gap=12;pw=W-L-R;maxv=max(r['mean_width_normalized_by_truth_rms'] for r in rows)*1.1;els=[]
 for j,m in enumerate(method_list):
  for i,a in enumerate(ALPHAS):
   v=next(s['methods'][m]['mean_width_normalized_by_truth_rms'] for s in summaries if s['alpha']==a);x=L+j*(pw/4)+i*(bw+gap);hh=(H-T-B)*v/maxv;y=H-B-hh;els.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw}" height="{hh:.1f}" fill="{["#555555","#d1495b","#5b8e7d","#1769aa"][j]}"/><text x="{x+bw/2}" y="{H-B+18}" text-anchor="middle">{1-a:.0%}</text>')
  els.append(f'<text x="{L+j*(pw/4)+bw}" y="{H-B+42}" text-anchor="middle">{m}</text>')
 svg=f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="100%" height="100%" fill="white"/><text x="{W/2}" y="24" text-anchor="middle" font-size="18">Regularized local conformal bands on fresh seeds 96-110</text><path d="M{L} {T}V{H-B}H{W-R}" fill="none" stroke="#333"/>{"".join(els)}<text x="{W/2}" y="{H-15}" text-anchor="middle">Nominal simultaneous coverage</text><text transform="translate(20 {H/2}) rotate(-90)" text-anchor="middle">Mean interval width / field RMS</text></svg>';base.with_suffix('.svg').write_text(svg,encoding='utf8');print(json.dumps({'floor_selection':{m:v['selected_rho'] for m,v in cv_details.items()},'summaries':summaries},indent=2))
if __name__=='__main__':main()
