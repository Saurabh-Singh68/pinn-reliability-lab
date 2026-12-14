"""Train reduced Burgers2D PINNs with exact periodicity via Fourier features."""
from pathlib import Path
import hashlib,json,time
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'benchmark/PINNacle'))
import torch,deepxde as dde
from src.pde.burgers import Burgers2D

def main():
 torch.set_num_threads(1);records=[];run=Path('runs');run.mkdir(exist_ok=True)
 for seed in range(142,152):
  dde.config.set_random_seed(seed);pde=Burgers2D();pde.training_points(domain=512,boundary=64,initial=64,test=512,mul=4)
  net=dde.nn.FNN([5,20,20,2],'tanh','Glorot normal').float()
  def features(x):return torch.cat([torch.sin(2*torch.pi*x[:,0:1]/4),torch.cos(2*torch.pi*x[:,0:1]/4),torch.sin(2*torch.pi*x[:,1:2]/4),torch.cos(2*torch.pi*x[:,1:2]/4),x[:,2:3]],dim=1)
  net.apply_feature_transform(features);model=pde.create_model(net);model.compile('adam',lr=1e-3);t0=time.perf_counter();history,state=model.train(iterations=500,display_every=500);elapsed=time.perf_counter()-t0
  path=run/f'research_burgers2d_periodic500_seed{seed}.pt';torch.save(net.state_dict(),path);digest=hashlib.sha256(path.read_bytes()).hexdigest()
  periodic_losses=[float(v) for v in history.loss_train[-1][4:]];records.append({'seed':seed,'checkpoint':str(path),'checkpoint_sha256':digest,'training_seconds':elapsed,'training_loss_final':[float(v) for v in history.loss_train[-1]],'periodic_loss_final':periodic_losses})
 summary={'case':'PINNacle Burgers2D COMSOL periodic reference','architecture':'Fourier periodic input transform [sin/cos(2pi x/4), sin/cos(2pi y/4), t] then 20x2 tanh MLP; output is exactly periodic','training':'DeepXDE/PyTorch Adam 1e-3, 500 steps; reduced point counts after official problem construction: domain 2048, boundary 256, initial 256, test 2048','records':records,'note':'fresh ten-seed holdout models; exact periodicity removes the soft periodic defect-boundary mismatch in the FDM evaluation'}
 Path('../../results/pinnacle_burgers2d_periodic_training_holdout.json').write_text(json.dumps(summary,indent=2),encoding='utf8');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
