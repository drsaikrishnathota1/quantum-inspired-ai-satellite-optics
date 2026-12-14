"""Run here using the environment in ../code/requirements.txt."""
import sys,itertools,numpy as np
from scipy.stats import binom,t,ncx2
from scipy.special import roots_laguerre
sys.path.insert(0,'../advanced')
import stress as s
def boundary(m,n,e):
 a=np.exp(-e)
 m=np.clip(m,a+1e-8,1-1e-8);n=np.clip(n,m*m,(1+a)*m-a)
 lo,hi=s.limits(m,n,e)
 v=(m-n)/(1-m)
 p=(1-m)/(1-v)
 q=1-p+p*v**1.5
 return lo,hi,q,lo+np.log(q)/(1.5*e)-(hi-lo)/2
def bins(N,p,k=96):
 # Enclose each integer count including both tails, integrating actual binomial masses.
 a,b=binom.ppf([1e-11,1-1e-11],N,p)
 u=np.unique(np.r_[0,np.linspace(a,b+1,k+1).astype(int),N+1])
 F=binom.cdf(u-1,N,p)
 return u[:-1]/N,(u[1:]-1)/N,np.diff(F)
def certificate(m,n,e,b,L,k=96):
 lo,hi,q,d=boundary(m,n,e)
 c=np.exp(b)
 def moment(m,n):
  return (sum(s.limits(m,n,e)))/2
 x,X,px=bins(L//2,m/c,k);y,Y,py=bins(L//2,n/c,k)
 lower=moment(c*X[:,None],c*y);upper=moment(c*x[:,None],c*Y)
 assert np.all(lower<=upper+1e-10)
 z,Z,pz=bins(L,q/c,k)
 return lo-s.single(z*c,e)@pz-px@np.maximum(abs(lower-lo),abs(upper-lo))@py
def pilot(raw,e,b,L):
 u,v=raw.T;c=np.exp(b);m=np.clip(c*u,np.exp(-e),1);n=np.clip(c*v,np.exp(-2*e),1)
 D=boundary(m,n,e)[3]
 se=np.sqrt((v*(1-v)+4*m*m*u*(1-u))/(L//10))
 # Variance proxy from derivatives of log extrapolation, with number of remaining gates per level
 noise=c/e*np.sqrt((4*u*(1-u)/m**2+.25*v*(1-v)/n**2)/(2*L//5))
 return D>np.sqrt(2/np.pi)*noise, v-c*u*u>2*se
def main():
 s.R=1000
 rows=[];cert=[];tests=[];summ=[]
 for group,axes in [('original',([500,1000],[30,80],[850,1550],['none','LN','GG'],[.2,1.5])),('additional',([650,850],[40,65],[980,1310],['none','LN','GG'],[.5,1.]))]:
  grid=list(itertools.product(*axes))
  for seed in range(10):
   rng=np.random.default_rng(716300+seed)
   chans=[s.channel(*p,seed=740+seed)[0] for p in grid]
   for e,b in [(1.,0.),(.6,.012)]:
    for L in [4000,40000,200000]:
     for i,T in enumerate(chans):
      y=T.mean()
      if seed==0:
       m,n,q=[np.exp(-z*e*T).mean() for z in (1,2,1.5)]
       lo,hi,qlo,D=boundary(m,n,e)
       gain=y+np.log(q)/(1.5*e)-abs((lo+hi)/2-y)
       assert D<=gain+1e-10 and qlo<=q+1e-10
       bound=certificate(m,n,e,b,L)
       cert.append(dict(grid=group,e=e,L=L,case=i,pop_lower=D,pop_gain=gain,finite_lower=bound))
      def get(g,f):return s.rates(T,g,f,e,b,1,rng)
      def I(g):return s.single(s.corrected(get(g,1)[:,0],b),e)
      def M(g):return s.estimate(s.corrected(get(g,.5),b),e)
      i0=I(L);m0=M(L)
      flag,old=pilot(get(L//5,.5),e,b,L)
      iv=I(L*4//5);mv=M(L*4//5)
      E=np.abs(np.array([i0,m0,np.where(flag,mv,iv),np.where(old,mv,iv),iv,mv])-y).mean(1)
      rows.append(dict(grid=group,seed=seed,e=e,L=L,case=i,I=E[0],M=E[1],rule=E[2],prior=E[3],I80=E[4],M80=E[5],two=flag.mean(),old_two=old.mean()))
 for g,e,L in dict.fromkeys((r['grid'],r['e'],r['L']) for r in rows):
  data=[r for r in rows if (r['grid'],r['e'],r['L'])==(g,e,L)]
  assert len(data)==480
  z=dict(grid=g,e=e,L=L)
  for k in list(data[0])[5:]:
   arr=np.array([r[k] for r in data]).reshape(10,48).mean(1)
   z[k]=arr.mean()
   if k=='rule':target=arr
   if k in ['I','M','prior','I80','M80']:
    diff=arr-np.array([r['rule'] for r in data]).reshape(10,48).mean(1)
    z[k+'_gain']=diff.mean();z[k+'_half']=t.ppf(.975,9)*diff.std(ddof=1)/np.sqrt(10)
  subset=[r for r in cert if (r['grid'],r['e'],r['L'])==(g,e,L)]
  for k in ['pop_lower','finite_lower']:z[k]=sum(r[k]>1e-10 for r in subset)
  summ.append(z)
  print(g,e,L,*[round(z[k]*1000,4) for k in ['I','M','rule','prior','two']],z['pop_lower'],z['finite_lower'])
 s.export('runs',rows);s.export('summary',summ);s.export('bounds',cert)
if __name__=='__main__':main()
