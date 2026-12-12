from pathlib import Path
import re
root=Path(__file__).resolve().parents[1]
repo=root/'benchmark/PINNacle'
source=(repo/'benchmark.py').read_text(encoding='utf-8')
pattern=r'pde_list = '+re.escape('\\')+r'\r?\n.*?(?=\r?\n# pde_list \+=)'
runner,n=re.subn(pattern,'pde_list = [Poisson1D]',source,count=1,flags=re.S)
if n!=1: raise RuntimeError('Could not isolate the pinned official PDE list')
old='from src.pde.poisson import Poisson2D_Classic, PoissonBoltzmann2D, Poisson3D_ComplexGeometry, Poisson2D_ManyArea, PoissonND'
new='from src.pde.poisson import Poisson1D, Poisson2D_Classic, PoissonBoltzmann2D, Poisson3D_ComplexGeometry, Poisson2D_ManyArea, PoissonND'
if old not in runner: raise RuntimeError('Expected official Poisson import was not found')
runner=runner.replace(old,new,1)
# PINNacle's tester callback builds a 2D Delaunay triangulation and fails on 1D.
old='''"callbacks": [
                    TesterCallback(log_every=command_args.log_every),
                    PlotCallback(log_every=command_args.plot_every, fast=True),
                    LossCallback(verbose=True),
                ]'''
new='''"callbacks": [LossCallback(verbose=True)]'''
if old not in runner: raise RuntimeError('Expected official callback block was not found')
runner=runner.replace(old,new,1)
(repo/'benchmark_poisson1d.py').write_text(runner,encoding='utf-8')
print('Wrote',repo/'benchmark_poisson1d.py')
