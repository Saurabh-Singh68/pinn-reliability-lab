"""Fit warning thresholds on E006 development seeds and evaluate on two holdouts."""
from pathlib import Path
import csv,json
import numpy as np
from scipy.stats import beta

R=Path(__file__).resolve().parents[1]/'results'
def read(path):
 return [x for x in csv.DictReader(path.open()) if x['method']=='linearized_boundary_aware' and x['bc_penalty']=='1.0' and x['converged']=='1']
def auc(y,s):
 p=[s[i] for i,v in enumerate(y) if v]; n=[s[i] for i,v in enumerate(y) if not v]
 return float(sum((a>b)+.5*(a==b) for a in p for b in n)/(len(p)*len(n)))
def threshold_youden(y,s):
 vals=sorted(set(s)); cand=[vals[0]-1]+[(a+b)/2 for a,b in zip(vals,vals[1:])]+[vals[-1]+1]
 return max(((sum(v and q>=t for v,q in zip(y,s))/sum(y)+sum((not v) and q<t for v,q in zip(y,s))/sum(1 for v in y if not v)-1,t) for t in cand),key=lambda z:z[0])[1]
def exact_ci(k,n):
 return [0.0 if k==0 else float(beta.ppf(.025,k,n-k+1)),1.0 if k==n else float(beta.ppf(.975,k+1,n-k))]
def main():
 files=[R/'allen_cahn_random_features.csv',R/'allen_cahn_random_features_seed500.csv',R/'allen_cahn_random_features_seed600.csv']; sets=[read(p) for p in files]; keys={'linearized_operator_cond':-1,'training_residual_rms':1,'boundary_mismatch_l2':1}; summary={'selection':'Youden-optimal threshold selected only on seeds 400-429, penalty 1, converged fits; tested unchanged on seeds 500-529 and 600-629. Positive means false reassurance.','definition':'relative solution L2 > 0.05 and estimated correction norm < 0.5 times true error norm','datasets':{},'locked_threshold_tests':{}}
 for label,rows in zip(('development_400_429','holdout_500_529','holdout_600_629'),sets): summary['datasets'][label]={'n_converged':len(rows),'false_reassurance':sum(r['false_reassurance']=='1' for r in rows)}
 for key,sign in keys.items():
  dev=sets[0]; y=[r['false_reassurance']=='1' for r in dev]; sc=[sign*float(r[key]) for r in dev]; th=threshold_youden(y,sc); out={'direction':'lower' if sign<0 else 'higher','threshold_on_transformed_score':float(th),'threshold_on_original_scale':float(-th if sign<0 else th),'development_auc':auc(y,sc),'holdouts':{}}
  all_y=[]; all_pred=[]
  for label,rows in zip(('holdout_500_529','holdout_600_629'),sets[1:]):
   yy=[r['false_reassurance']=='1' for r in rows]; ss=[sign*float(r[key]) for r in rows]; pred=[v>=th for v in ss]; tp=sum(a and b for a,b in zip(yy,pred)); fn=sum(a and not b for a,b in zip(yy,pred)); fp=sum(not a and b for a,b in zip(yy,pred)); tn=sum(not a and not b for a,b in zip(yy,pred))
   out['holdouts'][label]={'auc':auc(yy,ss),'tp':tp,'fn':fn,'fp':fp,'tn':tn,'n':len(rows)}; all_y+=yy; all_pred+=pred
  tp=sum(a and b for a,b in zip(all_y,all_pred)); fn=sum(a and not b for a,b in zip(all_y,all_pred)); fp=sum(not a and b for a,b in zip(all_y,all_pred)); tn=sum(not a and not b for a,b in zip(all_y,all_pred)); out['combined_holdouts']={'tp':tp,'fn':fn,'fp':fp,'tn':tn,'sensitivity':tp/(tp+fn),'sensitivity_exact_95_ci':exact_ci(tp,tp+fn),'specificity':tn/(tn+fp),'specificity_exact_95_ci':exact_ci(tn,tn+fp)}; summary['locked_threshold_tests'][key]=out
 summary['limitations']='Single manufactured Allen-Cahn operator, one grid, fixed random-feature architecture, penalty=1 only, 29/30 converged seeds per set. Raw condition threshold is grid/operator dependent; this is a candidate warning signal, not validated general-purpose certificate.'
 (R/'allen_cahn_warning_analysis.json').write_text(json.dumps(summary,indent=2),encoding='utf-8'); print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
