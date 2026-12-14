"""Independent artifact consistency checks for E021."""
from pathlib import Path
import csv,json
root=Path(__file__).resolve().parents[1]
d=json.loads((root/'results/pinnacle_heat_fdm_reproduction_check.json').read_text(encoding='utf-8'))
rs=d['records']; assert len(rs)==9 and set(d['seeds'])=={901,902,903}
with (root/'results/pinnacle_heat_fdm_reproduction_check.csv').open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
assert len(rows)==len(rs)
for a,b in zip(rs,rows):
    assert a['seed']==int(b['seed']) and a['grid_n']==int(b['grid_n'])
    assert a['model_state_sha256']==b['model_state_sha256']
    assert all(abs(float(a[k])-float(b[k]))<1e-12 for k in a if k not in ('seed','grid_n','model_state_sha256'))
for seed in d['seeds']:
    rr=sorted([r for r in rs if r['seed']==seed],key=lambda x:x['grid_n'])
    assert len({r['model_state_sha256'] for r in rr})==1
    assert all(rr[i+1]['defect_map_relative_l2_error']<rr[i]['defect_map_relative_l2_error'] for i in range(2))
    assert all(r['defect_map_relative_l2_error']<r['direct_fdm_map_relative_l2_error'] for r in rr)
assert (root/'results/pinnacle_heat_fdm_reproduction_check.svg').stat().st_size>500
print('E021 verified: 9 paired rows, 3 seeds, CSV/JSON agreement, model hashes, grid trend, baseline direction, SVG present.')
