import sys,numpy as np
sys.path.insert(0,'../advanced')
import stress as s
from scipy.stats import ncx2
from scipy.special import roots_laguerre
x,w=roots_laguerre(128)
r,j=np.meshgrid(np.linspace(.2,1.2,21),np.linspace(.05,.6,21))
T=ncx2.cdf(4*r.reshape(-1,1)**2,2,8*j.reshape(-1,1)**2*x)
y=1-np.exp(-2*r.ravel()**2/(1+4*j.ravel()**2))
probs=np.stack([np.exp(-k*T)@w for k in [1.,2.]],axis=1)
q=np.exp(-1.5*T)@w
a=np.exp(-1)
rows=[]
for seed in range(10):
 rng=np.random.default_rng(9913+seed)
 for N in [10000,17783,100000]:
  I=s.single(rng.binomial(2*N,q,size=(1000,441))/(2*N),1)
  X=rng.binomial(N,probs,size=(1000,441,2))/N
  M=s.estimate(X,1.)
  m,n=X[:,:,0],X[:,:,1]
  H=np.clip(-2*np.log(np.maximum(a,m))+.5*np.log(np.maximum(a*a,n)),0,1)
  m=np.clip(m,a+1e-8,1-1e-8)
  n=np.clip(n,m*m,(1+a)*m-a)
  P=np.clip(-2*np.log(m)+.5*np.log(n),0,1)
  E=abs(np.array([I,M,H,P])-y).mean(1)
  v=E.mean(1)
  rows.append(dict(seed=seed,N=N,I=v[0],M=v[1],raw=v[2],projected=v[3],wins_M_vs_P=(E[1]<E[3]).sum()))
s.export('grid',rows)
for N in [10000,17783,100000]:
 print(N,[np.mean([t[k] for t in rows if t['N']==N]).item() for k in list(rows[0])[2:]])
