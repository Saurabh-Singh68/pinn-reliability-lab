"""Exact-periodic Fourier-feature Burgers2D defect feasibility evaluation."""
from pathlib import Path
import csv,hashlib,json,sys,time
import numpy as np,torch
from scipy.interpolate import LinearNDInterpolator
from scipy.sparse import diags,bmat,eye,coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.stats import spearmanr,wilcoxon
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'benchmark/PINNacle')]
import deepxde as dde
from src.pde.burgers import Burgers2D
NU=.001;N=32

def periodic_ops(n,L):
 h=L/n;rows=[];cols=[];vals=[];m=n*n
 for i in range(n):
  for j in range(n):
   p=i*n+j
   for di,dj,val in ((-1,0,1),(1,0,1),(0,-1,1),(0,1,1),(0,0,-4)):
    rows.append(p);cols.append(((i+di)%n)*n+(j+dj)%n);vals.append(val/(h*h))
 lap=coo_matrix((vals,(rows,cols)),shape=(m,m)).tocsc();
 rx=[];cx=[];vx=[];ry=[];cy=[];vy=[]
 for i in range(n):
  for j in range(n):
   p=i*n+j;rx.extend([p,p]);cx.extend([((i+1)%n)*n+j,((i-1)%n)*n+j]);vx.extend([.5/h,-.5/h]);ry.extend([p,p]);cy.extend([i*n+(j+1)%n,i*n+(j-1)%n]);vy.extend([.5/h,-.5/h])
 return lap,coo_matrix((vx,(rx,cx)),shape=(m,m)).tocsc(),coo_matrix((vy,(ry,cy)),shape=(m,m)).tocsc()
def load_reference(pde,n):
 ref=pde.ref_data;times=np.unique(ref[:,2]);x=np.linspace(0,4,n,endpoint=False);X,Y=np.meshgrid(x,x,indexing='ij');q=np.c_[X.ravel(),Y.ravel()];u=np.empty((n,n,len(times),2))
 for k,t in enumerate(times):
  part=ref[np.isclose(ref[:,2],t)];
  for c in range(2):u[:,:,k,c]=LinearNDInterpolator(part[:,:2],part[:,3+c])(q).reshape(n,n)
  assert np.isfinite(u[:,:,k,:]).all(),f'interpolation outside convex hull at t={t}'
 init=[]
 for path in ('ref/burgers2d_init_u_0.dat','ref/burgers2d_init_v_0.dat'):
  a=np.loadtxt(path,encoding='utf-8');init.append(LinearNDInterpolator(a[:,:2],a[:,2])(q).reshape(n,n))
 return x,times,X,Y,u,np.stack(init,axis=-1)
def net_fields(seed,pde,x,times,X,Y,checkpoint):
 ck=Path('runs')/f'research_burgers2d_periodic500_seed{seed}.pt';assert ck.exists(),ck;digest=hashlib.sha256(ck.read_bytes()).hexdigest();net=dde.nn.FNN([5,20,20,2],'tanh','Glorot normal').float()
 def features(z):return torch.cat([torch.sin(2*torch.pi*z[:,0:1]/4),torch.cos(2*torch.pi*z[:,0:1]/4),torch.sin(2*torch.pi*z[:,1:2]/4),torch.cos(2*torch.pi*z[:,1:2]/4),z[:,2:3]],dim=1)
 net.apply_feature_transform(features);net.load_state_dict(torch.load(str(ck),map_location='cpu'));net.eval();T=np.broadcast_to(times[None,None,:],(len(x),len(x),len(times)));pts=np.c_[np.broadcast_to(X[:,:,None],T.shape).ravel(),np.broadcast_to(Y[:,:,None],T.shape).ravel(),T.ravel()];z=torch.tensor(pts,dtype=torch.float32,requires_grad=True);out=net(z);fields=[];resids=[]
 for c in range(2):
  g=torch.autograd.grad(out[:,c].sum(),z,create_graph=True,retain_graph=True)[0];ux,uy,ut=g[:,0],g[:,1],g[:,2];uxx=torch.autograd.grad(ux.sum(),z,create_graph=True,retain_graph=True)[0][:,0];uyy=torch.autograd.grad(uy.sum(),z,create_graph=True,retain_graph=True)[0][:,1];fields.append(out[:,c].detach().numpy().reshape(len(x),len(x),len(times)));conv=out[:,0]*ux+out[:,1]*uy;resids.append((ut+conv-NU*(uxx+uyy)).detach().numpy().reshape(len(x),len(x),len(times)))
 return digest,np.stack(fields,axis=-1),np.stack(resids,axis=-1)
def solve_defect(u,r,init,times,n,zero_ic=False):
 L=4.;lap,Dx,Dy=periodic_ops(n,L);m=n*n;dt=float(times[1]-times[0]);e=np.zeros_like(u);e[:,:,0,:]=0 if zero_ic else init-u[:,:,0,:]
 for k in range(1,len(times)):
  a,b=u[:,:,k,0].ravel(),u[:,:,k,1].ravel();rx,ry=r[:,:,k,0].ravel(),r[:,:,k,1].ravel();
  # Derivatives of the predicted velocity at the new time (periodic central stencil).
  ux=(Dx@a);uy=(Dy@a);vx=(Dx@b);vy=(Dy@b);Aadv=diags(a)@Dx+diags(b)@Dy
  M11=eye(m,format='csc')/dt+diags(ux)-NU*lap+Aadv;M22=eye(m,format='csc')/dt+diags(vy)-NU*lap+Aadv;M12=diags(uy);M21=diags(vx);M=bmat([[M11,M12],[M21,M22]],format='csc')
  rhs=np.r_[e[:,:,k-1,0].ravel()/dt-rx,e[:,:,k-1,1].ravel()/dt-ry];sol=spsolve(M,rhs);e[:,:,k,0]=sol[:m].reshape(n,n);e[:,:,k,1]=sol[m:].reshape(n,n)
 return e
def top_recall(error,score):
 k=int(np.ceil(.1*error.size));a=set(np.argpartition(error.ravel(),-k)[-k:]);b=set(np.argpartition(score.ravel(),-k)[-k:]);return len(a&b)/k
def evaluate(seed,pde,truth,init,x,times,X,Y):
 t0=time.perf_counter();h,u,r=net_fields(seed,pde,x,times,X,Y,None);residual_seconds=time.perf_counter()-t0;t0=time.perf_counter();c=solve_defect(u,r,init,times,N);aware_seconds=time.perf_counter()-t0;t0=time.perf_counter();c0=solve_defect(u,r,np.zeros_like(init),times,N,True);zero_seconds=time.perf_counter()-t0;err=truth-u;ee=np.linalg.norm(err[:,:,1:,:],axis=-1).ravel();scores={'residual':np.linalg.norm(r[:,:,1:,:],axis=-1).ravel(),'zero_constraint':np.linalg.norm(c0[:,:,1:,:],axis=-1).ravel(),'boundary_aware':np.linalg.norm(c[:,:,1:,:],axis=-1).ravel()};rows=[];rank={}
 for m,s in scores.items():rank[m]={'spearman':float(spearmanr(ee,s).statistic),'top_decile_recall':top_recall(ee,s)}
 rank['fit_quality']={'relative_l2_error':float(np.linalg.norm(err[:,:,1:,:])/np.linalg.norm(truth[:,:,1:,:]))}
 for cov in (.9,.75,.5):
  k=int(round((1-cov)*ee.size));
  for m,s in scores.items():
   bad=np.zeros(ee.size,dtype=bool);bad[np.argsort(s,kind='stable')[-k:]]=True;good=~bad
   rows.append({'seed':seed,'checkpoint_sha256':h,'coverage':cov,'method':m,'accepted_rmse':float(np.sqrt(np.mean(ee[good]**2))),'accepted_rmse_ratio_full':float(np.sqrt(np.mean(ee[good]**2))/np.sqrt(np.mean(ee**2))),'fraction_squared_error_removed':float(np.sum(ee[bad]**2)/np.sum(ee**2)),'n_cells':len(ee),'relative_l2_error':float(np.linalg.norm(err[:,:,1:,:])/np.linalg.norm(truth[:,:,1:,:])),'residual_evaluation_seconds':residual_seconds,'boundary_aware_solver_seconds':aware_seconds,'zero_constraint_solver_seconds':zero_seconds})
  bad=np.zeros(ee.size,dtype=bool);bad[np.argsort(ee,kind='stable')[-k:]]=True;good=~bad;rows.append({'seed':seed,'checkpoint_sha256':h,'coverage':cov,'method':'oracle_upper_bound','accepted_rmse':float(np.sqrt(np.mean(ee[good]**2))),'accepted_rmse_ratio_full':float(np.sqrt(np.mean(ee[good]**2))/np.sqrt(np.mean(ee**2))),'fraction_squared_error_removed':float(np.sum(ee[bad]**2)/np.sum(ee**2)),'n_cells':len(ee),'relative_l2_error':float(np.linalg.norm(err[:,:,1:,:])/np.linalg.norm(truth[:,:,1:,:])),'residual_evaluation_seconds':residual_seconds,'boundary_aware_solver_seconds':aware_seconds,'zero_constraint_solver_seconds':zero_seconds})
 return rows,rank,h

def main():
 torch.set_num_threads(1);dde.config.set_default_float('float32');pde=Burgers2D();x,t,X,Y,truth,init=load_reference(pde,N);rows=[];ranks=[];hashes={}
 for seed in range(142,152):
  rr,rank,h=evaluate(seed,pde,truth,init,x,t,X,Y);rows+=rr;ranks.append({'seed':seed,**rank});hashes[str(seed)]=h
 summaries=[];rng=np.random.default_rng(26026)
 for cov in (.9,.75,.5):
  grp=[r for r in rows if r['coverage']==cov];sm={'coverage':cov,'methods':{m:{'mean_accepted_rmse_ratio_full':float(np.mean([r['accepted_rmse_ratio_full'] for r in grp if r['method']==m])),'sd':float(np.std([r['accepted_rmse_ratio_full'] for r in grp if r['method']==m],ddof=1)),'mean_squared_error_removed':float(np.mean([r['fraction_squared_error_removed'] for r in grp if r['method']==m]))} for m in ('residual','zero_constraint','boundary_aware','oracle_upper_bound')}}
  for base in ('residual','zero_constraint'):
   diff=np.array([next(r['accepted_rmse_ratio_full'] for r in grp if r['seed']==seed and r['method']=='boundary_aware')-next(r['accepted_rmse_ratio_full'] for r in grp if r['seed']==seed and r['method']==base) for seed in range(142,152)]);boots=np.mean(rng.choice(diff,size=(20000,len(diff)),replace=True),axis=1);sm['boundary_aware_minus_'+base]={'mean_paired_difference':float(diff.mean()),'paired_bootstrap_95_ci':np.quantile(boots,[.025,.975]).tolist(),'exact_one_sided_wilcoxon_p':float(wilcoxon(diff,alternative='less',method='exact').pvalue),'n_seeds':10,'inference_note':'independent ten-seed holdout; paired seed is the inferential unit'}
  summaries.append(sm)
 tests=[(s['coverage'],b,s['boundary_aware_minus_'+b]['exact_one_sided_wilcoxon_p']) for s in summaries for b in ('residual','zero_constraint')];order=sorted(range(len(tests)),key=lambda i:tests[i][2]);adj={};last=0
 for rank_i,i in enumerate(order):last=max(last,min(1,(len(tests)-rank_i)*tests[i][2]));adj[i]=last
 for i,(cov,base,pv) in enumerate(tests):next(s for s in summaries if s['coverage']==cov)['boundary_aware_minus_'+base]['holm_adjusted_p']=adj[i]
 costs=[]
 for seed in range(142,152):
  row=next(r for r in rows if r['seed']==seed and r['coverage']==.9 and r['method']=='boundary_aware')
  residual=row['residual_evaluation_seconds'];aware=row['boundary_aware_solver_seconds'];zero=row['zero_constraint_solver_seconds']
  costs.append({'seed':seed,'residual_score_seconds':residual,'boundary_aware_total_seconds':residual+aware,'zero_constraint_total_seconds':residual+zero})
 out={'experiment':'E028 exact-periodic Burgers2D selective-risk holdout','case':'PINNacle Burgers2D COMSOL periodic reference; componentwise errors combined by Euclidean norm','training':'official Burgers2D PDE/IC, 20x2 tanh MLP on Fourier periodic coordinates, exactly periodic outputs, 500 Adam steps; reduced collocation: domain 2048, boundary 256, initial 256; seeds 142-151','evaluation':'reference/IC linearly interpolated from unstructured COMSOL points onto periodic 32x32 grid; local backward-Euler coupled FDM defect solve, central periodic stencils; score t>0','grid_shape':[N,N,len(t)],'seeds':list(range(142,152)),'checkpoint_hashes':hashes,'rank_metrics':ranks,'summaries':summaries,'evaluation_costs':{'per_seed':costs,'mean_residual_score_seconds':float(np.mean([r['residual_score_seconds'] for r in costs])),'mean_boundary_aware_total_seconds':float(np.mean([r['boundary_aware_total_seconds'] for r in costs])),'mean_zero_constraint_total_seconds':float(np.mean([r['zero_constraint_total_seconds'] for r in costs])),'mean_boundary_aware_to_residual_ratio':float(np.mean([r['boundary_aware_total_seconds']/r['residual_score_seconds'] for r in costs])),'note':'single-run wall-clock timings on this host; descriptive only, excludes model training, and is not a compute-matched comparison'},'records':rows,'limitations':'Ten independent test seeds following a separate three-seed development pilot. Coarse interpolation/grid and reduced collocation/training limit external validity; one new PDE/reference case; estimator costs are not matched; no claim of broad generalization or novelty.'}
 b=ROOT/'results/pinnacle_burgers2d_periodic_holdout';b.with_suffix('.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
 with b.with_suffix('.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 # Dependency-free plot of mean accepted error by retained coverage.
 W,H,L,R,T,B=720,420,75,25,45,70;covs=(.9,.75,.5);pw=W-L-R;ph=H-T-B;ymax=1.05
 def xy(i,val):return L+i*pw/(len(covs)-1),T+ph*(1-val/ymax)
 series=[]
 for m,col,label in [('boundary_aware','#1769aa','Boundary-aware defect'),('residual','#d1495b','Residual'),('zero_constraint','#5b8e7d','Zero-constraint'),('oracle_upper_bound','#333333','Oracle')]:
  vals=[s['methods'][m]['mean_accepted_rmse_ratio_full'] for s in summaries];pts=' '.join(f'{xx:.1f},{yy:.1f}' for xx,yy in (xy(i,v) for i,v in enumerate(vals)));series.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="3"/><text x="{W-190}" y="{T+16*len(series)}" fill="{col}" font-size="12">{label}</text>')
 labels=''.join(f'<text x="{xy(i,0)[0]}" y="{H-B+22}" text-anchor="middle">{c:.0%}</text>' for i,c in enumerate(covs));series_text=''.join(series);(ROOT/'results/pinnacle_burgers2d_periodic_holdout.svg').write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="100%" height="100%" fill="white"/><text x="{W/2}" y="22" text-anchor="middle" font-size="16">Burgers2D exact-periodic selective risk (10-seed holdout)</text><path d="M{L} {T}V{H-B}H{W-R}" fill="none" stroke="#333"/>{series_text}{labels}<text x="{W/2}" y="{H-15}" text-anchor="middle">Retained coverage</text><text transform="translate(18 {H/2}) rotate(-90)" text-anchor="middle">Accepted RMSE / full-domain RMSE</text></svg>',encoding='utf8')
 print(json.dumps({'rank_metrics':ranks,'summaries':summaries},indent=2))
if __name__=='__main__':main()

