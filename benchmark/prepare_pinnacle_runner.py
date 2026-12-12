"""Create a case-limited copy of the pinned official PINNacle runner."""
from pathlib import Path
import re
ROOT=Path(__file__).resolve().parents[1]
repo=ROOT/"benchmark/PINNacle"
source=(repo/"benchmark.py").read_text(encoding="utf-8")
pattern=r"pde_list = "+re.escape("\\")+r"\r?\n.*?(?=\r?\n# pde_list \+=)"
runner,count=re.subn(pattern,"pde_list = [Burgers1D]",source,count=1,flags=re.S)
if count!=1: raise RuntimeError("Could not isolate the official case list; inspect upstream changes before adapting")
(repo/"benchmark_burgers_smoke.py").write_text(runner,encoding="utf-8")
print("Wrote case-limited runner:",repo/"benchmark_burgers_smoke.py")
