"""Run with Python 3.12, numpy and scipy. All parameters are synthetic."""
import numpy as np,csv,itertools,time
from scipy.stats import binom,ncx2,qmc,gamma,norm,beta
from scipy.special import hyp1f1
from scipy.linalg import solve
from pathlib import Path
from time import perf_counter
start=perf_counter()
R=200
def export(name,rows):
 with open(name+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def channel(h,e,lam,noise,jitter,power=12,seed=33):
 # SI units after conversion
 E=np.deg2rad(e);D=1000*(np.sqrt((6371*np.sin(E))**2+h*(12742+h))-6371*np.sin(E))
 w0=.1;w=np.hypot(w0,lam*1e-9*D/(np.pi*w0))
 u=qmc.Sobol(3,seed=seed).random_base2(power)
 t=ncx2.cdf((1/w)**2,2,-8*(jitter*1e-6*D/w)**2*np.log(u[:,0]))
 if noise=='LN':g=np.exp(.5*norm.ppf(u[:,1])-.125)
 elif noise=='GG':g=gamma.ppf(u[:,1],4)*gamma.ppf(u[:,2],2)/8
 else:g=1.
 raw=t*g*np.exp(-.12/np.sin(E))
 return np.minimum(raw,1),np.mean(raw>1)
def limits(m,n,s):
 a=np.exp(-s);m=np.clip(m,a+1e-8,1-1e-8);n=np.clip(n,m*m,(1+a)*m-a)
 def val(u):
  v=np.clip((n-u*m)/(m-u),a,1);p=(m-v)/(u-v)
  return -(p*np.log(u)+(1-p)*np.log(v))/s
 return val(1.),val(a)
def estimate(x,s):
 return sum(limits(x[...,0],x[...,1],s))/2
def kernel(A,B,k):
 x=A[:,None,:];y=B[None,:,:]
 if k=='linear':return x[:,:,0]*y[:,:,0]+x[:,:,1]*y[:,:,1]
 if k=='RBF':return np.exp(-4*((x-y)**2).sum(2))
 return np.prod(np.sqrt(x*y)+np.sqrt((1-x)*(1-y)),axis=2)**(2*k)
def rates(T,L,w,eff,b,B,rng):
 # B consecutive gates share a state. Each probe arm uses independent blocks.
 s=1.5/(2-w);out=[]
 for size,level in [(int(L*w),s),(L-int(L*w),2*s)]:
  if size==0:continue
  assert size%B==0
  p=np.exp(-b-eff*level*T)
  if B==1: z=rng.binomial(size,p.mean(),R)
  else:
   k=np.arange(B+1)
   pmf=binom.pmf(k[:,None],B,p[None,:]).mean(1)
   assert abs(pmf.sum()-1)<1e-10
   z=rng.multinomial(size//B,(pmf/pmf.sum())[::-1],size=R)@k[::-1]
  out.append(z/size)
 return np.column_stack(out)
def corrected(x,b):return np.clip(x*np.exp(b),0,1)
def single(x,eff):return -np.log(np.maximum(x,np.exp(-1.5*eff)))/(1.5*eff)
def interval(raw,L,eff,b,B):
 # Simultaneous conservative interval from the two marginal chords.
 size=L//2
 if B==1:
  k=np.rint(raw*size);lo=beta.ppf(.0125,np.maximum(k,1),size-k+1);hi=beta.ppf(.9875,k+1,np.maximum(size-k,1))
  lo[k==0]=0;hi[k==size]=1
 else:
  rad=np.sqrt(np.log(80)/(2*(size//B)));lo=raw-rad;hi=raw+rad
 s=eff*np.array([1.,2.])
 l=-np.log(np.clip(hi*np.exp(b),np.exp(-s),1))/s
 u=(1-np.clip(lo*np.exp(b),np.exp(-s),1))/(1-np.exp(-s))
 return l.max(1),u.min(1)
def train(L,eff,b,seed):
 rng=np.random.default_rng(seed)
 def generate(n):
  y=rng.uniform(.02,.98,n);c=np.exp(rng.uniform(np.log(.5),np.log(30),n))
  q=hyp1f1((y*c)[:,None],c[:,None],-eff*np.array([1.,2.]))*np.exp(-b)
  return corrected(rng.binomial(L//2,q)/(L//2),b),y
 A,Y=generate(240);V,y=generate(400)
 for k in ['linear','RBF',1,4]:
  H=kernel(V,A,k);K=kernel(A,A,k)
  options=[]
  for reg in [1e-6,1e-4,.01,1.]:
   coef=solve(K+reg*np.eye(len(A)),Y-Y.mean(),assume_a='pos')
   options.append((abs(np.clip(H@coef+Y.mean(),0,1)-y).mean(),reg,coef))
  _,reg,coef=min(options,key=lambda t:t[0])
  yield k,A,coef,Y.mean(),reg
def main():
 grid=list(itertools.product([500,1000],[30,80],[850,1550],['none','LN','GG'],[.2,1.5]))
 chans=[channel(*args)[0] for args in grid]
 details=[]
 for args,T in zip(grid,chans):
  ref,cap=channel(*args,power=14,seed=80)
  details.append(dict(zip(['km','degrees','nm','model','urad'],args),mean=T.mean(),reference=ref.mean(),cap=cap))
 export('geometry',details)
 rows=[];fits=[];dur=[];bycase=[]
 for eff,b,B in [(1.,0.,1),(.6,.012,1),(.6,.012,20)]:
  for L in [4000,40000,200000]:
   rng=np.random.default_rng(893+L+B+int(eff*10))
   pred=[];features=[];truth=[];cover=[];width=[];choices=[]
   for i,T in enumerate(chans):
    y=T.mean();truth.extend([y]*R)
    def measure(n,w):return rates(T,n,w,eff,b,B,rng)
    z=measure(L,1.)[:,0];inv=single(corrected(z,b),eff)
    result={'inversion':inv}
    for w in [.25,.5,.75]:
     raw=measure(L,w);x=corrected(raw,b)
     result[str(w)]=estimate(x,eff*1.5/(2-w))
     if w==.5:
      features.extend(x)
      l,h=interval(raw,L,eff,b,B)
      cover.extend((l<=y)&(h>=y));width.extend(np.maximum(h-l,0))
      result['uncorrected']=estimate(raw,eff)
    # Pilot uses one fifth of all gates. Estimate excess over m^2 in silence units.
    pilot=measure(L//5,.5);m,n=pilot.T
    se=np.sqrt((n*(1-n)+4*m*m*np.exp(2*b)*m*(1-m))/(L//10))
    choice=(n-np.exp(b)*m*m)>2*se
    choices.extend(choice)
    # Simulate counterfactual independent continuations, use only selected branch.
    left=L*4//5
    result['adaptive']=np.where(choice,estimate(corrected(measure(left,.5),b),eff),single(corrected(measure(left,1.)[:,0],b),eff))
    pred.append(result)
    bycase.append(dict(case=i,L=L,eff=eff,B=B,**{k:abs(v-y).mean() for k,v in result.items()}))
   truth=np.array(truth);X=np.array(features)
   for key in pred[0]:
    err=np.concatenate([t[key] for t in pred])-truth
    rows.append(dict(L=L,eff=eff,b=b,B=B,method=key,MAE=abs(err).mean(),RMSE=np.sqrt(np.mean(err**2)),bias=err.mean(),MCSE=abs(err).reshape(-1,R).mean(0).std(ddof=1)/np.sqrt(R),coverage=np.mean(cover),width=np.mean(width),pilot_two=np.mean(choices)))
   if eff==.6 and L==40000:
    for seed in range(10):
     for k,A,coef,mu,reg in train(L,eff,b,seed):
      tick=perf_counter()
      yhat=np.clip(np.concatenate([kernel(Z,A,k)@coef for Z in np.array_split(X,40)])+mu,0,1)
      fits.append(dict(B=B,seed=seed,kernel=k,ridge=reg,MAE=abs(yhat-truth).mean()))
      dur.append(dict(B=B,seed=seed,kernel=k,seconds=perf_counter()-tick))
   print(L,eff,B,[round(t['MAE'],6) for t in rows[-6:]],np.mean(cover),np.mean(width),flush=True)
 for name,tab in [('stress',rows),('kernels',fits),('timings',dur),('cases',bycase)]:export(name,tab)
if __name__=='__main__': main()
