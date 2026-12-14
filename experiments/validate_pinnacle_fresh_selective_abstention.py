"""Independent E025 output/checkpoint/paired-statistics checks."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
from scipy.stats import wilcoxon
R=Path(__file__).resolve().parents[1];b=R/'results/pinnacle_burgers_selective_abstention_fresh';d=json.loads(b.with_suffix('.json').read_text(encoding='utf8'));rows=d['records'];seeds=list(range(111,126));assert d['seeds']==seeds and len(rows)==225
with b.with_suffix('.csv').open(newline='',encoding='utf8') as f: cr=list(csv.DictReader(f))
assert len(cr)==225
for a,c in zip(rows,cr):
 assert a['seed']==int(c['seed']) and a['coverage']==float(c['coverage']) and a['method']==c['method'] and a['checkpoint_sha256']==c['checkpoint_sha256']
 for k,v in a.items():
  if isinstance(v,(int,float)) and v is not None:assert abs(v-float(c[k]))<1e-10
 ck=list((R/'benchmark/PINNacle/runs').glob(f"*-research_1000_seed{a['seed']}/0-0/1000.pt"));assert len(ck)==1 and hashlib.sha256(ck[0].read_bytes()).hexdigest()==a['checkpoint_sha256']
for cov in d['coverage_levels']:
 group=[r for r in rows if r['coverage']==cov];assert len(group)==75
 for seed in seeds:
  sr=[r for r in group if r['seed']==seed];assert len(sr)==5
  q={r['method']:r for r in sr};assert q['oracle_upper_bound']['accepted_rmse_ratio_full']<=min(q[m]['accepted_rmse_ratio_full'] for m in ('residual','zero_constraint','boundary_aware'))+1e-12;assert q['random_expected']['accepted_rmse_ratio_full']==1
for s in d['summaries']:
 cov=s['coverage']
 for base in ('residual','zero_constraint'):
  diff=np.array([next(r['accepted_rmse_ratio_full'] for r in rows if r['coverage']==cov and r['method']=='boundary_aware' and r['seed']==seed)-next(r['accepted_rmse_ratio_full'] for r in rows if r['coverage']==cov and r['method']==base and r['seed']==seed) for seed in seeds])
  q=s['boundary_aware_minus_'+base];assert abs(diff.mean()-q['mean_paired_difference'])<1e-12 and wilcoxon(diff,alternative='less',method='exact').pvalue==q['exact_one_sided_wilcoxon_p']
assert (b.with_suffix('.svg')).stat().st_size>500
print('E025 verified: 225 fresh-seed rows/hashes, CSV/JSON, oracle/random baselines, and exact paired tests.')
