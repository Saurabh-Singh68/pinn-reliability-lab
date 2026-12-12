"""Evaluate the Allen-Cahn nonlinear-remainder proxy on seed and PDE holdouts."""
from pathlib import Path
import csv,json
from scipy.stats import beta

R=Path(__file__).resolve().parents[1]/'results'
def auc(y,s):
 p=[s[i] for i,v in enumerate(y) if v]; n=[s[i] for i,v in enumerate(y) if not v]
 return None if not p or not n else float(sum((a>b)+.5*(a==b) for a in p for b in n)/(len(p)*len(n)))
def youden(y,s):
 z=sorted(set(s)); cand=[z[0]-1]+[(a+b)/2 for a,b in zip(z,z[1:])]+[z[-1]+1]
 return max(((sum(v and q>=t for v,q in zip(y,s))/sum(y)+sum((not v) and q<t for v,q in zip(y,s))/sum(1 for v in y if not v)-1,t) for t in cand),key=lambda q:q[0])[1]
def ci(k,n):return [0.0 if k==0 else float(beta.ppf(.025,k,n-k+1)),1.0 if k==n else float(beta.ppf(.975,k+1,n-k))]
def classify(rows,key,sign,threshold):
 y=[r['false_reassurance']=='1' for r in rows]; p=[sign*float(r[key])>=threshold for r in rows];tp=sum(a and b for a,b in zip(y,p));fn=sum(a and not b for a,b in zip(y,p));fp=sum(not a and b for a,b in zip(y,p));tn=sum(not a and not b for a,b in zip(y,p))
 return {'n':len(rows),'events':sum(y),'tp':tp,'fn':fn,'fp':fp,'tn':tn,'sensitivity':None if not sum(y) else tp/sum(y),'specificity':tn/sum(1 for v in y if not v),'sensitivity_ci':None if not sum(y) else ci(tp,tp+fn),'specificity_ci':ci(tn,tn+fp),'auc':auc(y,[sign*float(r[key]) for r in rows])}
def main():
 ac=[r for r in csv.DictReader((R/'allen_cahn_remainder_proxy.csv').open()) if r['converged']=='1']; dev=[r for r in ac if r['seed_range_start']=='400']; y=[r['false_reassurance']=='1' for r in dev]
 # In Allen-Cahn, lower estimated remainder values indicate underestimation.
 sign=-1; threshold=youden(y,[sign*float(r['estimated_remainder_proxy']) for r in dev])
 out={'threshold_fit':'Allen-Cahn seed range 400-429 only; lower estimated nonlinear Taylor remainder flags underestimation','threshold_transformed_score':threshold,'threshold_original_proxy_upper_bound':-threshold,'allen_cahn':{},'burgers_transfer':{}}
 for start in ('400','500','600'):
  q=[r for r in ac if r['seed_range_start']==start];out['allen_cahn'][start]=classify(q,'estimated_remainder_proxy',sign,threshold)
 for file,label in [('nonlinearity_stress.csv','Burgers_development_0_19'),('nonlinearity_stress_seed100.csv','Burgers_holdout_100_119')]:
  q=[r for r in csv.DictReader((R/file).open()) if r['method']=='linearized_boundary_aware' and r['converged']=='1'];out['burgers_transfer'][label]=classify(q,'estimated_remainder_proxy',sign,threshold)
  out['burgers_transfer'][label]['auc_if_high_proxy_flags_failure']=auc([r['false_reassurance']=='1' for r in q],[float(r['estimated_remainder_proxy']) for r in q])
 out['interpretation']='Proxy direction reverses across Allen-Cahn and Burgers. It is not a cross-PDE warning without operator-aware calibration. Burgers holdout has no positive cases.'
 (R/'remainder_proxy_transfer.json').write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
