"""Run from check/. Uses installed NumPy/SciPy and sibling advanced."""
import itertools,sys,numpy as np
from scipy.stats import t
sys.path.insert(0,'../advanced')
import stress as s
s.R=1000
L=200000
out=[];case=[]
for group,axes in [('original',([500,1000],[30,80],[850,1550],['none','LN','GG'],[.2,1.5])),('additional',([650,850],[40,65],[980,1310],['none','LN','GG'],[.5,1.]))]:
 for seed in range(10):
  rng=np.random.default_rng(375120+seed)
  grid=list(itertools.product(*axes))
  Ts=np.stack([s.channel(*p,seed=420+seed)[0] for p in grid])
  y=Ts.mean(1)[:,None]
  for eff,b in [(1.,0.),(.6,.012)]:
   raw=np.stack([s.rates(T,L,.5,eff,b,1,rng) for T in Ts])
   single=np.stack([s.rates(T,L,1.,eff,b,1,rng)[:,0] for T in Ts])
   for fac,offset in ([(1,0)] if eff==1 else [(1,0),(.95,0),(1.05,0),(1,-.001),(1,.001)]):
    e=eff*fac;bg=b+offset
    I=s.single(s.corrected(single,bg),e)
    X=s.corrected(raw,bg)
    M=s.estimate(X,e)
    a=np.exp(-e);m,n=X.transpose(2,0,1)
    def extrap(m,n):
     return np.clip((-2*np.log(np.maximum(a,m))+.5*np.log(np.maximum(n,a*a)))/e,0,1)
    H=extrap(m,n)
    m=np.clip(m,a+1e-8,1-1e-8)
    P=extrap(m,np.clip(n,m*m,(1+a)*m-a))
    E=abs(np.stack([I,M,H,P])-y).mean(2)
    assert np.isfinite(E).all()
    v=E.mean(1)
    out.append(dict(grid=group,seed=seed,eff=eff,assumed_eff=e,assumed_b=bg,I=v[0],M=v[1],raw=v[2],projected=v[3],gain_I=v[0]-v[1],gain_raw=v[2]-v[1],gain_projected=v[3]-v[1],wins_I=(E[0]>E[1]).sum(),wins_projected=(E[3]>E[1]).sum()))
    if fac==1 and offset==0:
     for i,params in enumerate(grid):
      case.append(dict(grid=group,seed=seed,eff=eff,case=i,params=str(params),I=E[0,i],M=E[1,i],raw=E[2,i],projected=E[3,i]))
s.export('seed_results',out);s.export('case_results',case)
keys=['grid','eff','assumed_eff','assumed_b'];summary=[]
for combo in dict.fromkeys(tuple(d[k] for k in keys) for d in out):
 a=[d for d in out if tuple(d[k] for k in keys)==combo]
 assert len(a)==10
 z=dict(zip(keys,combo))
 for k in list(a[0])[5:]:
  values=np.array([d[k] for d in a]);z[k]=values.mean()
  if k.startswith('gain'):
   half=t.ppf(.975,9)*values.std(ddof=1)/np.sqrt(10)
   z[k+'_lo']=z[k]-half;z[k+'_hi']=z[k]+half
 summary.append(z)
 print(combo, np.round(np.array([z[k] for k in ['I','M','raw','projected','gain_projected_lo','gain_projected_hi']])*1e6,3),z['wins_I'],z['wins_projected'])
s.export('paired_summary',summary)
