"""Independent integrity/direction checks for E018 artifacts."""
from pathlib import Path
import csv,hashlib,json,math
ROOT=Path(__file__).resolve().parents[1]
j=json.loads((ROOT/'results/pinnacle_burgers_architecture_grid_holdout.json').read_text(encoding='utf-8'))
with (ROOT/'results/pinnacle_burgers_architecture_grid_holdout.csv').open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
seeds=j['seeds'];assert seeds==[72,73,74] and len(rows)==6
assert len({r['checkpoint_sha256'] for r in rows if r['space_factor']=='1'})==3
for seed in seeds:
 pair=[r for r in rows if int(r['seed'])==seed];assert len(pair)==2
 coarse=next(r for r in pair if r['space_factor']=='1');fine=next(r for r in pair if r['space_factor']=='2')
 assert coarse['checkpoint_sha256']==fine['checkpoint_sha256']
 for key in ('correction_norm_ratio','spearman_abs_error','top_decile_recall'):
  c=float(coarse[key]);v=float(fine[key]);assert (v<c if key=='correction_norm_ratio' else v>c),(seed,key,c,v)
 run_files=list((ROOT/'benchmark/PINNacle/runs').glob(f'*-research_arch100x5_seed{seed}_threads1/0-0/1000.pt'))
 assert len(run_files)==1,(seed,run_files)
 digest=hashlib.sha256(run_files[0].read_bytes()).hexdigest();assert digest==coarse['checkpoint_sha256']
assert len(j['records'])==6
print('E018 validation passed: 3 unique checkpoints, 6 rows, hashes match completed runs; all 3 seeds improved rank/top-decile and lowered correction norm ratio on the fixed 2x2 grid.')
for metric in ('correction_norm_ratio','spearman_abs_error','top_decile_recall'):
 c=[float(r[metric]) for r in rows if r['space_factor']=='1'];f=[float(r[metric]) for r in rows if r['space_factor']=='2']
 print(metric,'coarse_mean=',sum(c)/3,'refined_mean=',sum(f)/3,'coarse_median=',sorted(c)[1],'refined_median=',sorted(f)[1])
