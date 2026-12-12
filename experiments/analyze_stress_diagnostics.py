"""Exploratory, regime-stratified diagnostic AUC analysis for E003."""
from pathlib import Path
import csv,json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]; RESULTS=ROOT/'results'
SCORES=('estimated_remainder_proxy','training_residual_rms','linearized_operator_cond')
def auc(rows,key):
 pos=[float(r[key]) for r in rows if float(r['solution_rel_l2'])>.5]
 neg=[float(r[key]) for r in rows if float(r['solution_rel_l2'])<=.5]
 if not pos or not neg:return None
 return float(sum((a>b)+.5*(a==b) for a in pos for b in neg)/(len(pos)*len(neg)))
def analyze(file,seed):
 rows=[r for r in csv.DictReader(file.open()) if r['method']=='linearized_boundary_aware']
 groups={}
 for r in rows:groups.setdefault((r['nu'],r['amplitude']),[]).append(r)
 result={'boundary_aware_rows':len(rows),'seeds':len(set(r['seed'] for r in rows)),'poor_error_threshold':'>0.5 relative L2','regimes_with_both_classes':{},'macro_regime_auc':{}}
 eligible={k:v for k,v in groups.items() if auc(v,SCORES[0]) is not None}
 result['regimes_with_both_classes']={f'nu={k[0]},A={k[1]}':{'poor':sum(float(r['solution_rel_l2'])>.5 for r in v),'total':len(v)} for k,v in eligible.items()}
 rng=np.random.default_rng(9182+seed)
 for score in SCORES:
  vals=[auc(v,score) for v in eligible.values()]; vals=[v for v in vals if v is not None]
  boot=[]
  for _ in range(10000):
   group_vals=[]
   for v in eligible.values():
    sample=[v[i] for i in rng.integers(0,len(v),len(v))]
    q=auc(sample,score)
    if q is not None:group_vals.append(q)
   if group_vals:boot.append(float(np.mean(group_vals)))
  result['macro_regime_auc'][score]={'mean':float(np.mean(vals)) if vals else None,'bootstrap_95_ci':[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))] if boot else None,'eligible_regimes':len(vals)}
 return result
def main():
 out={'development_seed_range_0_19':analyze(RESULTS/'nonlinearity_stress.csv',0),'holdout_seed_range_100_119':analyze(RESULTS/'nonlinearity_stress_seed100.csv',100),'interpretation':'Exploratory; the >0.5 error threshold is descriptive, and holdout has few eligible regimes. No performance threshold or model selection was fit.'}
 (RESULTS/'stress_diagnostic_analysis.json').write_text(json.dumps(out,indent=2),encoding='utf-8'); print(json.dumps(out,indent=2))
if __name__=='__main__':main()
