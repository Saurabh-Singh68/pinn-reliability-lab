"""Evaluate fixed and h^2-scaled condition warnings across evaluation grids."""
from pathlib import Path
import csv,json
import numpy as np
from scipy.stats import beta

R=Path(__file__).resolve().parents[1]/'results'
def auc(y,s):
 p=[s[i] for i,v in enumerate(y) if v]; n=[s[i] for i,v in enumerate(y) if not v]
 return float(sum((a>b)+.5*(a==b) for a in p for b in n)/(len(p)*len(n)))
def best_threshold(y,s):
 z=sorted(set(s)); c=[z[0]-1]+[(a+b)/2 for a,b in zip(z,z[1:])]+[z[-1]+1]
 return max(((sum(v and q<t for v,q in zip(y,s))/sum(y)+sum((not v) and q>=t for v,q in zip(y,s))/sum(1 for v in y if not v)-1,t) for t in c),key=lambda q:q[0])[1]
def ci(k,n):return [0.0 if k==0 else float(beta.ppf(.025,k,n-k+1)),1.0 if k==n else float(beta.ppf(.975,k+1,n-k))]
def counts(rows,key,threshold):
 y=[r['false_reassurance']=='1' for r in rows]; pred=[float(r[key])<threshold for r in rows]
 tp=sum(a and b for a,b in zip(y,pred)); fn=sum(a and not b for a,b in zip(y,pred)); fp=sum(not a and b for a,b in zip(y,pred)); tn=sum(not a and not b for a,b in zip(y,pred))
 return {'n':len(rows),'positive':sum(y),'tp':tp,'fn':fn,'fp':fp,'tn':tn,'sensitivity':tp/(tp+fn),'sensitivity_exact_95_ci':ci(tp,tp+fn),'specificity':tn/(tn+fp),'specificity_exact_95_ci':ci(tn,tn+fp),'auc':auc(y,[-float(r[key]) for r in rows])}
def main():
 rows=[r for r in csv.DictReader((R/'condition_grid_sweep.csv').open()) if r['fit_converged']=='1']; dev=[r for r in rows if r['seed_range_start']=='400' and r['eval_grid_points']=='401']; y=[r['false_reassurance']=='1' for r in dev]
 raw_dev_threshold=best_threshold(y,[float(r['raw_condition_number']) for r in dev]); norm_dev_threshold=best_threshold(y,[float(r['h2_scaled_condition']) for r in dev]); old_raw_threshold=296497.73950205784
 summary={'threshold_selection':'Youden threshold selected using converged development seeds 400-429 at 401 evaluation points only. Raw comparator also includes the previous locked E006 threshold. Holdout seeds 500-529 and 600-629 are not used to select thresholds.','thresholds':{'raw_dev401':raw_dev_threshold,'raw_E006_locked':old_raw_threshold,'h2_scaled_dev401':norm_dev_threshold},'holdouts_by_grid':{}}
 for grid in (101,201,401,801):
  test=[r for r in rows if r['seed_range_start'] in ('500','600') and int(r['eval_grid_points'])==grid]
  summary['holdouts_by_grid'][str(grid)]={'raw_E006_locked':counts(test,'raw_condition_number',old_raw_threshold),'h2_scaled_locked':counts(test,'h2_scaled_condition',norm_dev_threshold)}
 summary['limitations']='One stationary Allen-Cahn equation, fixed random-feature model, penalty 1; same trained prediction is evaluated at multiple grids. h^2 scaling is an empirical normalization requiring testing on unseen operators, boundary conditions and architectures.'
 (R/'condition_grid_analysis.json').write_text(json.dumps(summary,indent=2),encoding='utf-8'); print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
