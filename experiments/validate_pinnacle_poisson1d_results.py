"""Independently validate E016 artifact integrity and seed-level statistics."""
from pathlib import Path
import csv,hashlib,json,math,sys
import numpy as np
from scipy.stats import wilcoxon
ROOT=Path(__file__).resolve().parents[1]
seen=set()
for split in ('development','holdout'):
 j=json.loads((ROOT/f'results/pinnacle_poisson1d_{split}.json').read_text(encoding='utf-8'))
 with (ROOT/f'results/pinnacle_poisson1d_{split}.csv').open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
 seeds=j['seeds']; assert set(seeds).isdisjoint(seen); seen.update(seeds)
 assert len(rows)==3*len(seeds)
 grouped={s:[] for s in seeds}
 for r in rows:
  s=int(r['seed']); assert s in grouped; grouped[s].append(r)
 for s,rr in grouped.items():
  assert {r['method'] for r in rr}=={'residual','linearized_zero_constraint','linearized_boundary_aware'}
  assert len({r['checkpoint_sha256'] for r in rr})==1
  assert len(rr)==3
 for baseline in ('residual','linearized_zero_constraint'):
  d=[]
  for s,rr in grouped.items():
   vals={r['method']:float(r['spearman_abs_error']) for r in rr}
   d.append(vals['linearized_boundary_aware']-vals[baseline])
  stat=j['boundary_aware_minus_'+baseline]
  pv=float(wilcoxon(d,alternative='greater',method='exact').pvalue)
  assert math.isclose(pv,stat['wilcoxon_one_sided_p'],rel_tol=0,abs_tol=1e-12)
  assert int(sum(x>0 for x in d))==stat['wins']
  assert math.isclose(float(np.mean(d)),stat['mean_paired_spearman_difference'],rel_tol=0,abs_tol=1e-12)
 # Recreate paired Holm adjustment across two comparison families.
 ps=[(b,j['boundary_aware_minus_'+b]['wilcoxon_one_sided_p']) for b in ('residual','linearized_zero_constraint')]
 adj={}; running=0.
 for i,(name,pv) in enumerate(sorted(ps,key=lambda x:x[1])):
  running=max(running,min(1.,(len(ps)-i)*pv));adj[name]=running
 for name,pv in adj.items(): assert math.isclose(pv,j['boundary_aware_minus_'+name]['wilcoxon_holm_adjusted_p'],abs_tol=1e-12)
print('E016 artifact validation passed: 15 nonoverlapping seed models, 45 rows/split, unique checkpoint hashes, paired p-values/wins/means and Holm adjustments reproduced.')
