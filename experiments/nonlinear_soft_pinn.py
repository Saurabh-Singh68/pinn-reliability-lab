"""Nonlinear soft-BC random-feature PINN and local defect estimator experiment."""
from pathlib import Path
import csv,json
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import rankdata,wilcoxon

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results'
NU=.1; RIDGE=1e-5
def basis(x,w,b):
    z=x[:,None]*w[None,:]+b[None,:]; t=np.tanh(z); s=1-t*t
    phi=np.column_stack((np.ones(len(x)),t))
    d1=np.column_stack((np.zeros(len(x)),s*w[None,:]))
    d2=np.column_stack((np.zeros(len(x)),-2*t*s*w[None,:]**2))
    return phi,d1,d2
def metrics(score,truth):
    k=max(1,int(np.ceil(.1*len(truth))))
    return float(np.corrcoef(rankdata(score),rankdata(truth))[0,1]),float(len(set(np.argpartition(score,-k)[-k:])&set(np.argpartition(truth,-k)[-k:]))/k),float(np.mean(np.abs(score-truth)))
def correction_map(x,u,du,residual,bc,h):
    n=len(x)-1; m=n-1; lo=-NU/h**2-u[1:-1]/(2*h); di=2*NU/h**2+du[1:-1]; hi=-NU/h**2+u[1:-1]/(2*h)
    A=np.diag(di)+np.diag(hi[:-1],1)+np.diag(lo[1:],-1); rhs=-residual[1:-1].copy()
    rhs[0]-=lo[0]*bc[0]; rhs[-1]-=hi[-1]*bc[1]
    return np.r_[bc[0],np.linalg.solve(A,rhs),bc[1]]
def main():
    tx=(np.arange(100)+.5)/100; x=np.linspace(0,1,401); h=x[1]-x[0]
    # Manufactured stationary viscous Burgers operator F(u)=-nu*u''+u*u'-f=0.
    exact=lambda z:np.sin(np.pi*z)
    forcing=lambda z:NU*np.pi**2*np.sin(np.pi*z)+np.pi*np.sin(np.pi*z)*np.cos(np.pi*z)
    f=forcing(tx); fe=forcing(x); truth_sol=exact(x); penalties=(.1,1.,10.); hidden=10; rows=[]
    for seed in range(30):
        rng=np.random.default_rng(seed); w=rng.uniform(-3,3,hidden); b=rng.uniform(-1,1,hidden)
        phi,d1,d2=basis(tx,w,b); bphi,_,_=basis(np.array([0.,1.]),w,b); rootp=np.sqrt(penalties)
        for penalty,rp in zip(penalties,rootp):
            def fun(c):
                u=phi@c; ux=d1@c; return np.r_[-NU*(d2@c)+u*ux-f,rp*(bphi@c),np.sqrt(RIDGE)*c]
            def jac(c):
                u=phi@c; ux=d1@c
                J=-NU*d2+u[:,None]*d1+ux[:,None]*phi
                return np.vstack((J,rp*bphi,np.sqrt(RIDGE)*np.eye(len(c))))
            opt=least_squares(fun,np.zeros(hidden+1),jac=jac,max_nfev=300,xtol=1e-10,ftol=1e-10,gtol=1e-10)
            pe,p1e,p2e=basis(x,w,b); pred=pe@opt.x; du=p1e@opt.x
            resid=-NU*(p2e@opt.x)+pred*du-fe; bc=(-float(pred[0]),-float(pred[-1]))
            abs_err=np.abs(truth_sol-pred)
            scores={'raw_residual':np.abs(resid),'linearized_residual_only':np.abs(correction_map(x,pred,du,resid,(0.,0.),h)),'linearized_boundary_aware':np.abs(correction_map(x,pred,du,resid,bc,h))}
            for name,score in scores.items():
                rho,rec,mae=metrics(score[1:-1],abs_err[1:-1])
                rows.append({'seed':seed,'bc_penalty':penalty,'method':name,'converged':int(opt.success),'nfev':opt.nfev,'solution_rel_l2':float(np.linalg.norm(pred-truth_sol)/np.linalg.norm(truth_sol)),'boundary_mismatch_l2':float(np.linalg.norm(bc)),'spearman':rho,'top10_recall':rec,'error_map_mae':mae})
    OUT.mkdir(exist_ok=True)
    with (OUT/'nonlinear_soft_pinn.csv').open('w',newline='',encoding='utf-8') as fcsv:
        wr=csv.DictWriter(fcsv,fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    summary={'design':{'equation':'-0.1 u_xx + u u_x = f, exact u=sin(pi x), soft Dirichlet zero','seeds':30,'hidden_features':hidden,'collocation_points':len(tx),'evaluation_points':len(x),'boundary_penalties':penalties,'ridge':RIDGE,'optimizer':'SciPy least_squares with analytic parameter Jacobian','scope':'nonlinear 1-D random-feature PINN; fixed hidden features, trained output coefficients'},'groups':{}}
    for p in penalties:
        g={}; summary['groups'][str(p)]=g
        for method in ('raw_residual','linearized_residual_only','linearized_boundary_aware'):
            rr=[r for r in rows if r['bc_penalty']==p and r['method']==method]
            g[method]={m:{'mean':float(np.mean([r[m] for r in rr])),'sd':float(np.std([r[m] for r in rr],ddof=1))} for m in ('solution_rel_l2','boundary_mismatch_l2','spearman','top10_recall','error_map_mae')}
            g[method]['convergence_rate']=float(np.mean([r['converged'] for r in rr]))
        a=np.array([r['spearman'] for r in rows if r['bc_penalty']==p and r['method']=='linearized_boundary_aware']); b=np.array([r['spearman'] for r in rows if r['bc_penalty']==p and r['method']=='linearized_residual_only'])
        delta=a-b; test=wilcoxon(a,b,alternative='greater',method='auto'); rng=np.random.default_rng(20261212+int(p*10)); boot=np.mean(rng.choice(delta,size=(10000,len(delta)),replace=True),axis=1)
        g['paired_boundary_vs_residual_only']={'wilcoxon_statistic':float(test.statistic),'wilcoxon_p_one_sided':float(test.pvalue),'n':len(a),'mean_spearman_delta':float(delta.mean()),'bootstrap_95_ci_mean_delta':[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))]}
    (OUT/'nonlinear_soft_pinn.json').write_text(json.dumps(summary,indent=2),encoding='utf-8'); print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
