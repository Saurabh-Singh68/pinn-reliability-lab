"""Independent integrity and summary checks for E022 outputs."""
from pathlib import Path
import csv,json
import numpy as np
from scipy.stats import wilcoxon
ROOT=Path(__file__).resolve().parents[1];base=ROOT/'results/pinnacle_burgers_selective_abstention';d=json.loads(base.with_suffix('.json').read_text(encoding='utf-8'));rows=d['records']
assert len(rows)==225 and d['seeds']==list(range(56,71))
with base.with_suffix('.csv').open(newline='',encoding='utf-8') as f:cr=list(csv.DictReader(f))
assert len(cr)==len(rows)
for a,b in zip(rows,cr):
 assert a['seed']==int(b['seed']) and a['coverage']==float(b['coverage']) and a['method']==b['method']
 assert a['checkpoint_sha256']==b['checkpoint_sha256']
 for k,v in a.items():
  if isinstance(v,(int,float)) and v is not None: assert abs(v-float(b[k]))<1e-11,(k,v,b[k])
orig=json.loads((ROOT/'results/pinnacle_burgers_maps_holdout.json').read_text(encoding='utf-8'))
byhash={r['seed']:r['checkpoint_sha256'] for r in orig['records'] if r['method']=='residual'}
for r in rows: assert r['checkpoint_sha256']==byhash[r['seed']]
for cov in d['coverage_levels']:
 group=[r for r in rows if r['coverage']==cov]
 assert len(group)==75
 for seed in d['seeds']:
  sr=[r for r in group if r['seed']==seed];assert len(sr)==5
  q={r['method']:r for r in sr}
  assert q['oracle_upper_bound']['accepted_rmse_ratio_full']<=min(q[m]['accepted_rmse_ratio_full'] for m in ('residual','zero_constraint','boundary_aware'))+1e-12
  assert q['random_expected']['accepted_rmse_ratio_full']==1.0
  assert q['boundary_aware']['fraction_squared_error_removed']>=q['boundary_aware']['rejected_fraction']-1e-12
for seed in d['seeds']:
 for method in ('residual','zero_constraint','boundary_aware','oracle_upper_bound'):
  v=[r['accepted_rmse_ratio_full'] for r in rows if r['seed']==seed and r['method']==method]
  assert v[2]<=v[1]<=v[0],(seed,method,v)
for s in d['summaries']:
 cov=s['coverage'];bm=s['methods']['boundary_aware']['mean_accepted_rmse_ratio_full']
 vals=[r['accepted_rmse_ratio_full'] for r in rows if r['coverage']==cov and r['method']=='boundary_aware']
 assert abs(np.mean(vals)-bm)<1e-12
 for base_name in ('residual','zero_constraint'):
  dif=np.array([next(r['accepted_rmse_ratio_full'] for r in rows if r['coverage']==cov and r['method']=='boundary_aware' and r['seed']==seed)-next(r['accepted_rmse_ratio_full'] for r in rows if r['coverage']==cov and r['method']==base_name and r['seed']==seed) for seed in d['seeds']])
  assert abs(float(np.mean(dif))-s['boundary_aware_minus_'+base_name]['mean_paired_difference'])<1e-12
  assert float(wilcoxon(dif,alternative='less',method='exact').pvalue)==s['boundary_aware_minus_'+base_name]['exact_one_sided_wilcoxon_p']
assert (base.with_suffix('.svg')).stat().st_size>600
print('E022 verified: 225 rows; holdout hashes, coverage, oracle ordering, selective-risk trends, CSV/JSON and exact seed-level tests match.')
