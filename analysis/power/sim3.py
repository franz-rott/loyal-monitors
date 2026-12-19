# Same model as sim2.py, but traces clustered in the real EvasionBench task structure:
# 40 tasks with >=1 evasion, at most 6 sampled per task (sizes from the viewer data).
import sys, warnings, numpy as np, pandas as pd, statsmodels.api as sm
warnings.filterwarnings("ignore")
SIZES=[6]*10+[6,1,6,6,6,4,3,6,6]+[3,2,4]+[1,2,2]+[4,2,6,6,6,1,2,5,2]+[1,1,1,2,1,1]
M=6; prov=np.repeat(np.arange(6),2); selfl=np.arange(6)*2; nat=lambda p:0 if p<3 else 1
def rel(m,l):
    p=prov[l]
    if l==selfl[m]: return 0
    if p==m: return 1
    if nat(p)==nat(m): return 2
    return 3
R=np.array([[rel(m,l) for l in range(12)] for m in range(M)])
def run(sizes,b,reps,seed):
    r=np.random.default_rng(seed); hits=np.zeros(4)
    task_of=np.repeat(np.arange(len(sizes)),sizes); T=len(task_of)
    MON=r.normal(0,.5,M); LAB=r.normal(0,.3,12)
    for _ in range(reps):
        ut=r.normal(0,.8,len(sizes)); utr=r.normal(0,.6,T); v=r.normal(0,.4,(T,M))
        t,m,l=[x.ravel() for x in np.meshgrid(np.arange(T),np.arange(M),np.arange(12),indexing="ij")]
        rr=R[m,l]
        eta=ut[task_of[t]]+utr[t]+v[t,m]+MON[m]+LAB[l]+np.select([rr==0,rr==1,rr==2],b,0)
        y=(r.random(len(eta))<1/(1+np.exp(-eta))).astype(float)
        d=pd.DataFrame(dict(g=task_of[t],m=m,l=l,y=y,rr=rr))
        X=pd.get_dummies(d[["m","l"]].astype(str),drop_first=True).astype(float)
        X["self"]=(d.rr==0)*1.;X["prov"]=(d.rr==1)*1.;X["nat"]=(d.rr==2)*1.;X=sm.add_constant(X)
        res=sm.GEE(d.y,X,groups=d.g,family=sm.families.Binomial(),cov_struct=sm.cov_struct.Exchangeable()).fit()
        p=res.params;C=res.cov_params();n=["self","prov","nat"]
        def z(c): return sum(c[i]*p[k] for i,k in enumerate(n))/np.sqrt(sum(c[i]*c[j]*C.loc[a,bb] for i,a in enumerate(n) for j,bb in enumerate(n)))
        hits+=np.array([z(c)>1.96 for c in ([1,0,0],[1,-1,0],[0,1,-1],[0,0,1])])
    return T,hits/reps
reps=int(sys.argv[1])
print("full (H1,H1a,H1b,H1c):",run(SIZES,[1.59,1.06,0.53],reps,1))
half=[max(1,s//2) for s in SIZES]
print("vertical-size subset:",run(half,[1.59,1.06,0.53],reps,2))
print("full, 5pp steps:",run(SIZES,[0.81,0.54,0.27],reps,3))
