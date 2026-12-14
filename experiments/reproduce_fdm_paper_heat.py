"""Small reproduction check of residual-driven FDM PINN error estimation on heat."""
from pathlib import Path
import argparse,csv,hashlib,json,math,time
import numpy as np
import torch
from scipy.linalg import solve_banded
from scipy.stats import wilcoxon

ROOT=Path(__file__).resolve().parents[1]
ALPHA=0.05; FREQ=2; K=FREQ*math.pi

def make_net(seed):
    torch.manual_seed(seed)
    layers=[]; dims=[2,20,20,20,1]
    for a,b in zip(dims[:-1],dims[1:]):
        layer=torch.nn.Linear(a,b,dtype=torch.float64)
        torch.nn.init.xavier_normal_(layer.weight); torch.nn.init.zeros_(layer.bias); layers += [layer]
        if b!=1: layers += [torch.nn.Tanh()]
    return torch.nn.Sequential(*layers)

def solution(net,xt):
    x,t=xt[:,0:1],xt[:,1:2]
    return torch.sin(K*x)+t*x*(1-x)*net(xt)

def residual(net,xt):
    z=xt.detach().clone().requires_grad_(True)
    u=solution(net,z);g=torch.autograd.grad(u.sum(),z,create_graph=True)[0]
    uxx=torch.autograd.grad(g[:,0].sum(),z,create_graph=True)[0][:,0:1]
    return g[:,1:2]-ALPHA*uxx

def run(seed,steps,train_n,grids):
    net=make_net(seed);opt=torch.optim.Adam(net.parameters(),lr=1e-3)
    gen=torch.Generator().manual_seed(seed+91000);start=time.perf_counter()
    for _ in range(steps):
        xt=torch.rand((train_n,2),generator=gen,dtype=torch.float64)
        loss=residual(net,xt).square().mean();opt.zero_grad();loss.backward();opt.step()
    elapsed=time.perf_counter()-start;net.eval();out=[]
    state_bytes=b''.join(v.detach().cpu().numpy().tobytes() for v in net.state_dict().values())
    state_hash=hashlib.sha256(state_bytes).hexdigest()
    for n in grids:
        xs=np.linspace(0,1,n);ts=np.linspace(0,1,n);dx=xs[1]-xs[0];dt=ts[1]-ts[0]
        X,T=np.meshgrid(xs,ts,indexing='ij');coords=torch.tensor(np.c_[X.ravel(),T.ravel()],dtype=torch.float64)
        with torch.enable_grad():
            pred=solution(net,coords).detach().numpy().reshape(n,n)
            rr=residual(net,coords).detach().numpy().reshape(n,n)
        truth=np.sin(K*X)*np.exp(-ALPHA*K*K*T);trueerr=truth-pred
        m=n-2;lam=ALPHA*dt/(2*dx*dx)
        # (I-dt/2 L) e[n+1]=(I+dt/2 L)e[n]-dt/2(R[n]+R[n+1])
        ab=np.zeros((3,m));ab[0,1:]=-lam;ab[1,:]=1+2*lam;ab[2,:-1]=-lam
        e=np.zeros((n,n))
        for it in range(n-1):
            prev=e[1:-1,it]
            rhs=(1-2*lam)*prev
            rhs=rhs.copy();rhs[1:]+=lam*prev[:-1];rhs[:-1]+=lam*prev[1:]
            rhs-=dt*0.5*(rr[1:-1,it]+rr[1:-1,it+1])
            e[1:-1,it+1]=solve_banded((1,1),ab,rhs,check_finite=False)
        # Direct-FDM reference solve for the original heat PDE, Crank-Nicolson.
        fdm=np.zeros((n,n));ic=np.sin(K*xs)
        fdm[:,0]=ic
        for it in range(n-1):
            prev=fdm[1:-1,it];rhs=(1-2*lam)*prev
            rhs=rhs.copy();rhs[1:]+=lam*prev[:-1];rhs[:-1]+=lam*prev[1:]
            fdm[1:-1,it+1]=solve_banded((1,1),ab,rhs,check_finite=False)
        # interior, t>0; evaluate map agreement and global L2 estimation error.
        sl=(slice(1,-1),slice(1,None));et=trueerr[sl];er=e[sl];ef=(fdm-pred)[sl]
        denom=np.linalg.norm(et)
        out.append({'seed':seed,'model_state_sha256':state_hash,'steps':steps,'train_collocation_points':train_n,'grid_n':n,'grid_points':n*n,'training_seconds':elapsed,'final_train_residual_rms':float(loss.detach().sqrt()),'defect_map_relative_l2_error':float(np.linalg.norm(er-et)/denom),'direct_fdm_map_relative_l2_error':float(np.linalg.norm(ef-et)/denom),'defect_error_norm_ratio':float(np.linalg.norm(er)/denom),'direct_fdm_error_norm_ratio':float(np.linalg.norm(ef)/denom),'defect_rmse':float(np.sqrt(np.mean((er-et)**2))),'direct_fdm_rmse':float(np.sqrt(np.mean((ef-et)**2)))})
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=[901,902,903]);p.add_argument('--steps',type=int,default=1000);p.add_argument('--train-n',type=int,default=2048);p.add_argument('--grids',nargs='+',type=int,default=[16,32,64]);a=p.parse_args()
    torch.set_num_threads(1);records=[]
    for s in a.seeds: records.extend(run(s,a.steps,a.train_n,a.grids))
    summaries=[]
    rng=np.random.default_rng(21021)
    for n in a.grids:
        rs=[r for r in records if r['grid_n']==n]
        d=np.array([r['direct_fdm_map_relative_l2_error']-r['defect_map_relative_l2_error'] for r in rs])
        boots=np.mean(rng.choice(d,size=(20000,len(d)),replace=True),axis=1)
        try: p=float(wilcoxon(d,alternative='greater',method='exact').pvalue)
        except ValueError: p=None
        summaries.append({'grid_n':n,'n_seeds':len(d),'mean_defect_relative_l2_error':float(np.mean([r['defect_map_relative_l2_error'] for r in rs])),'mean_direct_fdm_relative_l2_error':float(np.mean([r['direct_fdm_map_relative_l2_error'] for r in rs])),'mean_paired_gain_direct_minus_defect':float(np.mean(d)),'paired_bootstrap_95_ci':np.quantile(boots,[.025,.975]).tolist(),'exact_one_sided_wilcoxon_p':p,'inference_note':'n=3 exploratory; intervals and p-value are not confirmatory'})
    summary={'experiment':'E021 closest-paper heat FDM estimator reproduction check','reference':'Krasowski et al., arXiv:2603.15526v1; heat setup alpha=0.05, frequency=2, domain [0,1]x[0,1]','design':'hard-constrained 3x20 tanh PINN, Adam lr=1e-3; residual-driven heat-error equation solved by Crank-Nicolson; compare direct-FDM-solution minus PINN','seeds':a.seeds,'steps':a.steps,'train_collocation_points':a.train_n,'grids':a.grids,'records':records,'seed_level_summaries':summaries,'status':'implementation reproduction check, reduced training budget and seed count; not a full reproduction or claim of paper result'}
    base=ROOT/'results/pinnacle_heat_fdm_reproduction_check'
    base.with_suffix('.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    with base.with_suffix('.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    # Small dependency-free SVG so the experiment remains renderable offline.
    W,H=760,460;left,right,top,bottom=85,30,35,75;plotw=W-left-right;ploth=H-top-bottom
    means=[np.mean([r['defect_map_relative_l2_error'] for r in records if r['grid_n']==n]) for n in a.grids]
    means2=[np.mean([r['direct_fdm_map_relative_l2_error'] for r in records if r['grid_n']==n]) for n in a.grids]
    ymax=max(means+means2)*1.15
    def xy(i,v): return left+i*plotw/max(1,len(a.grids)-1), top+ploth*(1-v/ymax)
    lines=[]
    for vals,color,label in ((means,'#1769aa','Residual driven defect FDM'),(means2,'#d1495b','Direct FDM solution')):
        pts=' '.join(f'{x:.1f},{y:.1f}' for x,y in (xy(i,v) for i,v in enumerate(vals)))
        lines.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="3"/>')
        for i,v in enumerate(vals):
            x,y=xy(i,v);lines.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"/>')
    labels=''.join(f'<text x="{xy(i,0)[0]}" y="{H-bottom+28}" text-anchor="middle">{n} x {n}</text>' for i,n in enumerate(a.grids))
    line_text=''.join(lines)
    svg=f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="100%" height="100%" fill="white"/><text x="{W/2}" y="24" text-anchor="middle" font-size="18">Heat PINN error-map error by evaluation grid (mean of {len(a.seeds)} seeds)</text><path d="M{left} {top}V{H-bottom}H{W-right}" fill="none" stroke="#333"/>{line_text}{labels}<text x="{W/2}" y="{H-18}" text-anchor="middle">Evaluation grid (space x time)</text><text transform="translate(22 {H/2}) rotate(-90)" text-anchor="middle">Relative L2 error of estimated error map</text><text x="{left+20}" y="{top+18}" fill="#1769aa">Residual driven defect FDM</text><text x="{left+20}" y="{top+40}" fill="#d1495b">Direct FDM solution</text></svg>'
    base.with_suffix('.svg').write_text(svg,encoding='utf-8')
    print(json.dumps({'experiment':summary['experiment'],'n_records':len(records),'seed_level_summaries':summaries},indent=2))
if __name__=='__main__':main()
