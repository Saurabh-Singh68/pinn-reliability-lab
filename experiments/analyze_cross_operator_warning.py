"""Apply the locked Allen-Cahn warning threshold to Burgers stress results."""
from pathlib import Path
import csv,json

R=Path(__file__).resolve().parents[1]/'results'; THRESHOLD=1.8531108718878615; H=1/400
def analyze(path):
 rows=[r for r in csv.DictReader(path.open()) if r['method']=='linearized_boundary_aware' and r['converged']=='1']; y=[r['false_reassurance']=='1' for r in rows]; s=[float(r['linearized_operator_cond'])*H*H for r in rows]; pred=[v<THRESHOLD for v in s]; tp=sum(a and b for a,b in zip(y,pred)); fn=sum(a and not b for a,b in zip(y,pred)); fp=sum(not a and b for a,b in zip(y,pred)); tn=sum(not a and not b for a,b in zip(y,pred)); pos=[s[i] for i,v in enumerate(y) if v]; neg=[s[i] for i,v in enumerate(y) if not v]
 return {'n':len(rows),'false_reassurance_events':sum(y),'threshold':THRESHOLD,'tp':tp,'fn':fn,'fp':fp,'tn':tn,'sensitivity':None if not sum(y) else tp/sum(y),'specificity':None if not sum(not v for v in y) else tn/sum(not v for v in y),'auc':None if not pos or not neg else sum((a<b)+.5*(a==b) for a in pos for b in neg)/(len(pos)*len(neg)),'scaled_condition_range':[min(s),max(s)]}
def main():
 out={'threshold_origin':'selected on Allen-Cahn development set and grid 401; applied unchanged to Burgers','burgers_development_seeds_0_19':analyze(R/'nonlinearity_stress.csv'),'burgers_seed_holdout_100_119':analyze(R/'nonlinearity_stress_seed100.csv'),'interpretation':'Cross-PDE transfer fails at the locked threshold; this is a negative result. The Burgers holdout contains no false-reassurance positives, so sensitivity/AUC cannot be estimated there.'}
 (R/'cross_operator_warning_analysis.json').write_text(json.dumps(out,indent=2),encoding='utf-8'); print(json.dumps(out,indent=2))
if __name__=='__main__':main()
