"""Integrity checks for E024 new-seed regularized conformal test."""
from pathlib import Path
import csv,json,hashlib,math
import numpy as np
from scipy.stats import beta,wilcoxon
R=Path(__file__).resolve().parents[1];b=R/'results/pinnacle_burgers_regularized_conformal';d=json.loads(b.with_suffix('.json').read_text(encoding='utf8'));rows=d['records'];assert len(rows)==120 and d['test_seeds']==list(range(96,111));assert not set(d['calibration_seeds'])&set(d['test_seeds'])
with b.with_suffix('.csv').open(newline='',encoding='utf8') as f:cr=list(csv.DictReader(f))
assert len(cr)==len(rows)
for a,c in zip(rows,cr):
 assert a['seed']==int(c['seed']) and a['method']==c['method'] and a['alpha']==float(c['alpha']) and a['checkpoint_sha256']==c['checkpoint_sha256']
 assert abs(a['mean_width_normalized_by_truth_rms']-float(c['mean_width_normalized_by_truth_rms']))<1e-10
for seed in d['test_seeds']:
 rr=[r for r in rows if r['seed']==seed];assert len(rr)==8
 for r in rr:
  ck=list((R/'benchmark/PINNacle/runs').glob(f'*-research_1000_seed{seed}/0-0/1000.pt'));assert len(ck)==1
  assert hashlib.sha256(ck[0].read_bytes()).hexdigest()==r['checkpoint_sha256']
  assert r['trajectory_covered']==(r['max_error_radius_ratio']<=1+1e-12)
for method,info in d['cv_floor_selection'].items():
 cand=info['candidates'];chosen=info['selected_rho'];assert chosen in d['floor_candidates'];feasible=[x for x in cand if x['feasible']];pool=feasible or cand;assert chosen==min(pool,key=lambda x:x['mean_width_both_alphas'])['rho']
for s in d['summaries']:
 assert s['calibration_order_statistic_1based']==math.ceil((len(d['calibration_seeds'])+1)*(1-s['alpha']))
 for m,v in s['methods'].items():
  assert v['empirical_simultaneous_coverage']==v['test_covered_seeds']/15
  assert v['n_test_seeds']==15
for key,rs in d['calibration_max_ratios'].items():
 assert len(rs)==15
 a,m=key.split('_',1);alpha=float(a);q=sorted(x['max_ratio'] for x in rs)[math.ceil(16*(1-alpha))-1];assert abs(q-d['calibration_multipliers'][key])<1e-10
assert (b.with_suffix('.svg')).stat().st_size>500
print('E024 verified: 120 new-seed rows and checkpoint hashes, dev-selected floors, calibration quantiles, CSV/JSON, test coverage records, and SVG.')
