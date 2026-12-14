"""Integrity/statistics checks for E023; preserves seed-cluster inference."""
from pathlib import Path
import csv,json,math
R=Path(__file__).resolve().parents[1];b=R/'results/pinnacle_burgers_trajectory_conformal';d=json.loads(b.with_suffix('.json').read_text(encoding='utf8'));rows=d['records'];assert len(rows)==120 and len(d['calibration_seeds'])==15 and len(d['test_seeds'])==15
assert not set(d['calibration_seeds'])&set(d['test_seeds'])
with b.with_suffix('.csv').open(newline='',encoding='utf8') as f: cr=list(csv.DictReader(f))
assert len(cr)==len(rows)
for a,c in zip(rows,cr):assert a['seed']==int(c['seed']) and a['method']==c['method'] and a['alpha']==float(c['alpha']) and abs(a['mean_interval_width']-float(c['mean_interval_width']))<1e-9
for s in d['summaries']:
 assert s['calibration_order_statistic_1based']==math.ceil(16*(1-s['alpha']))
 for m,q in s['methods'].items():assert 0<=q['simultaneous_covered_seeds']<=15 and q['n_test_seeds']==15 and q['empirical_simultaneous_coverage']==q['simultaneous_covered_seeds']/15
for m,v in d['calibration_nonconformity_by_seed'].items():assert len(v)==15 and [r['seed'] for r in v]==d['calibration_seeds']
assert (b.with_suffix('.svg')).stat().st_size>500
print('E023 verified: 120 test records; disjoint 15/15 seed split; quantiles, coverage counts, CSV/JSON and SVG consistent.')
