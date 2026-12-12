"""Extract and validate the three-seed 1,000-step PINNacle Burgers pilot."""
from pathlib import Path
import csv, hashlib, json, re
import numpy as np
from scipy.stats import t
ROOT=Path(__file__).resolve().parents[1]; BASE=ROOT/"benchmark/PINNacle/runs"
rows=[]
for seed in (41,42,43):
 matches=sorted(BASE.glob(f"*-research_1000_seed{seed}")); assert len(matches)==1,(seed,matches)
 run=matches[0]/"0-0"; loss=np.atleast_2d(np.loadtxt(run/"loss.txt")); err=np.atleast_2d(np.loadtxt(run/"errors.txt")); log=(run/"log.txt").read_text(encoding="utf-8")
 assert loss.shape==(2,10) and err.shape==(1,10),(seed,loss.shape,err.shape)
 elapsed=float(re.search(r"'train' took ([0-9.]+) s",log).group(1))
 h=hashlib.sha256((run/"1000.pt").read_bytes()).hexdigest()
 rows.append({"seed":seed,"elapsed_seconds":elapsed,"training_loss_final":float(loss[-1,1]),"validation_mse":float(err[-1,2]),"validation_mae":float(err[-1,1]),"validation_max_abs_error":float(err[-1,3]),"validation_l1_relative_error":float(err[-1,4]),"validation_l2_relative_error":float(err[-1,5]),"validation_centered_rmse":float(err[-1,6]),"checkpoint_sha256":h})
vals=np.array([r["validation_l2_relative_error"] for r in rows]); half=float(t.ppf(.975,len(vals)-1)*vals.std(ddof=1)/np.sqrt(len(vals)))
out={"experiment":"E012","benchmark":"PINNacle Burgers1D","benchmark_commit":"6f8d69c9c84c41d19644e4ceebdc64c4a11d3adf","method":"vanilla PINN, Adam","iterations":1000,"architecture":"20x2 tanh","device":"CPU","python":"3.9.25","torch":"2.0.0+cpu","deepxde":"1.8.1","reference":"bundled PINNacle Burgers 1D trajectory","n_runs":len(rows),"per_seed":rows,"l2_relative_error_mean":float(vals.mean()),"l2_relative_error_sd":float(vals.std(ddof=1)),"l2_relative_error_mean_t95_ci":[float(vals.mean()-half),float(vals.mean()+half)],"statistical_test":None,"status":"short-budget three-seed pilot, 5% of default 20,000 iterations; only one method, descriptive interval only, not a benchmark reproduction"}
(ROOT/"results/pinnacle_burgers_1000.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
with (ROOT/"results/pinnacle_burgers_1000.csv").open("w",newline="",encoding="utf-8") as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps(out,indent=2))
