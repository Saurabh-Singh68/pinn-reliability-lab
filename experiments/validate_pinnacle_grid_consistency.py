from pathlib import Path
import csv, hashlib, json
root=Path(__file__).resolve().parents[1]
checks=[
 ('pinnacle_burgers_grid_consistency.json','pinnacle_burgers_grid_consistency.csv',4, [71,72,73,74]),
 ('pinnacle_burgers_grid_consistency_20x2_holdout.json','pinnacle_burgers_grid_consistency_20x2_holdout.csv',15,list(range(56,71))),
]
for jf,cf,n,seeds in checks:
 data=json.loads((root/'results'/jf).read_text(encoding='utf-8'))
 rows=data['records']
 assert len(rows)==n and [r['seed'] for r in rows]==seeds, jf
 with (root/'results'/cf).open(newline='',encoding='utf-8') as f: csvrows=list(csv.DictReader(f))
 assert len(csvrows)==n, cf
 for r,c in zip(rows,csvrows):
  assert int(c['seed'])==r['seed']
  assert c['checkpoint_sha256']==r['checkpoint_sha256']
  assert all(abs(float(c[k])-float(r[k]))<1e-12 for k in r if k not in ('seed','checkpoint_sha256'))
  matches=list((root/'benchmark'/'PINNacle'/'runs').glob(f"*-research_*_seed{r['seed']}*/0-0/1000.pt"))
  assert len(matches)==1,(r['seed'],matches)
  digest=hashlib.sha256(matches[0].read_bytes()).hexdigest()
  assert digest==r['checkpoint_sha256'],(r['seed'],'checkpoint hash')
 print(f'{jf}: {n} rows, CSV/JSON and checkpoint hashes verified')
# The comparison is descriptive; assert the observed separation without presenting it as inferential.
e=json.loads((root/'results/pinnacle_burgers_grid_consistency.json').read_text())['records']
c=json.loads((root/'results/pinnacle_burgers_grid_consistency_20x2_holdout.json').read_text())['records']
assert min(r['coarse_fine_relative_map_disagreement'] for r in e)>max(r['grid_disagreement_relative'] for r in c)
assert all(r['fine_top_decile_recall']<r['coarse_top_decile_recall'] for r in c)
assert all(r['fine_map_relative_l2_error']>r['coarse_map_relative_l2_error'] for r in c)
print('Observed architecture separation and 20x2 fine-grid trade-off verified.')
