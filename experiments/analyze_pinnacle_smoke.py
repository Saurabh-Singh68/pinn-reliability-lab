"""Extract and validate the three-run PINNacle Burgers smoke pilot."""
from pathlib import Path
import csv, json, re
import numpy as np
from scipy.stats import t
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"benchmark/PINNacle/runs"
RUNS={41:"12.12-12.32.38-research_seed41",42:"12.12-12.30.06-research_smoke",43:"12.12-12.32.51-research_seed43"}
rows=[]
for seed,name in RUNS.items():
 run=BASE/name/"0-0"; loss=np.atleast_2d(np.loadtxt(run/"loss.txt")); err=np.atleast_2d(np.loadtxt(run/"errors.txt")); log=(run/"log.txt").read_text(encoding="utf-8")
 assert loss.shape==(2,10) and err.shape==(1,10), (seed,loss.shape,err.shape)
 elapsed=float(re.search(r"'train' took ([0-9.]+) s",log).group(1))
 rows.append({"seed":seed,"elapsed_seconds":elapsed,"training_loss_final":float(loss[-1,1]),"validation_mse":float(err[-1,2]),"validation_mae":float(err[-1,1]),"validation_max_abs_error":float(err[-1,3]),"validation_l1_relative_error":float(err[-1,4]),"validation_l2_relative_error":float(err[-1,5]),"validation_centered_rmse":float(err[-1,6])})
vals=np.array([r["validation_l2_relative_error"] for r in rows]); half=float(t.ppf(.975,len(vals)-1)*vals.std(ddof=1)/np.sqrt(len(vals)))
summary={"experiment":"E011","benchmark":"PINNacle Burgers1D","benchmark_commit":"6f8d69c9c84c41d19644e4ceebdc64c4a11d3adf","method":"vanilla PINN, Adam","iterations":100,"architecture":"20x2 tanh","device":"CPU","python":"3.9.25","torch":"2.0.0+cpu","deepxde":"1.8.1","reference":"bundled PINNacle Burgers 1D trajectory","n_runs":len(rows),"per_seed":rows,"l2_relative_error_mean":float(vals.mean()),"l2_relative_error_sd":float(vals.std(ddof=1)),"l2_relative_error_mean_t95_ci":[float(vals.mean()-half),float(vals.mean()+half)],"statistical_test":None,"status":"three-seed smoke pilot only; 100-iteration budget is far below paper benchmark settings, no method comparison or inferential claim"}
(ROOT/"results/pinnacle_burgers_smoke.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
with (ROOT/"results/pinnacle_burgers_smoke.csv").open("w",newline="",encoding="utf-8") as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps(summary,indent=2))
