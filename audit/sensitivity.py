"""Run from audit/ beside advanced/ with the same Python packages."""
import sys,itertools
sys.path.insert(0,'../advanced')
import stress as s
import numpy as np
from scipy.stats import t
from scipy.stats import ncx2
from scipy.special import roots_laguerre
S=10;R=1000;s.R=R;L=200000
grid=list(itertools.product([500,1000],[30,80],[850,1550],['none','LN','GG'],[.2,1.5]))
rows=[];results=[];checks=[]
def summarize(x):
 a=np.asarray(x);mu=a.mean();ci=t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))
 return [mu,mu-ci,mu+ci]
for seed in range(S):
 rng=np.random.default_rng(81201+seed)
 chans=[s.channel(*p,seed=100+seed)[0] for p in grid]
 for eff,b in [(1,0),(1,.012),(.6,0),(.6,.012)]:
  errors=[]
  for T in chans:
   def get(f):return s.corrected(s.rates(T,L,f,eff,b,1,rng),b)
   I=s.single(get(1)[:,0],eff)
   x=get(.5)
   M=s.estimate(x,eff)
   log=-np.log(np.maximum(x,np.exp(-eff*np.array([1.,2.]))))/eff
   linear=np.clip(2*log[:,0]-.5*log[:,1],0,1)
   vals=[I,M,linear]+[s.estimate(get(f),1.5*eff/(2-f)) for f in [.6,.7,.75,.8,.85,.9]]
   errors.append(abs(np.array(vals)-T.mean()).mean(1))
  a=np.array(errors)
  for j,name in enumerate(['inversion','balanced','log_extrapolation','60','70','75','80','85','90']):
   rows.append(dict(seed=seed,eff=eff,b=b,method=name,MAE=a[:,j].mean(),gap=(a[:,0]-a[:,j]).mean(),wins=(a[:,j]<a[:,0]).sum()))
 # original aperture grid, independent count draws, no reuse of stored moments
 x,w=roots_laguerre(128)
 r,j=np.meshgrid(np.linspace(.2,1.2,21),np.linspace(.05,.6,21))
 T=ncx2.cdf(4*r.reshape(-1,1)**2,2,8*j.reshape(-1,1)**2*x)
 y=1-np.exp(-2*r.ravel()**2/(1+4*j.ravel()**2))
 probs=np.stack([np.exp(-k*T)@w for k in [1.,2.]],axis=1)
 for N in [10000,17783,100000]:
  I=s.single(rng.binomial(2*N,np.exp(-1.5*T)@w,size=(R,441))/(2*N),1)
  M=s.estimate(rng.binomial(N,probs,size=(R,441,2))/N,1)
  p,q=abs(I-y).mean(0),abs(M-y).mean(0)
  checks.append(dict(seed=seed,N=N,reduction=100*(1-q.mean()/p.mean()),gap=(p-q).mean(),wins=(p>q).sum()))
s.export('seeds',rows);s.export('aperture',checks)
for e,b,k in dict.fromkeys((r['eff'],r['b'],r['method']) for r in rows):
 a=[r for r in rows if (r['eff'],r['b'],r['method'])==(e,b,k)]
 mu,lo,hi=summarize([r['gap'] for r in a])
 results.append(dict(eff=e,b=b,method=k,MAE=np.mean([r['MAE'] for r in a]),gap=mu,low=lo,high=hi,mean_wins=np.mean([r['wins'] for r in a])))
s.export('factorial',results)
for N in [10000,17783,100000]:
 a=[r for r in checks if r['N']==N];print(N,summarize([r['reduction'] for r in a]),[r['wins'] for r in a])
