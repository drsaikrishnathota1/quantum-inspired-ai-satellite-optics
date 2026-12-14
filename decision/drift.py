"""Alarm test for changing receiver states. Target = mean over the complete window."""
from select_probe import *
def decision(r,e,b,L):
 u,v=r.T
 sigma=np.sqrt((v*(1-v)+4*u*u*np.exp(2*b)*u*(1-u))/(L//10))
 return pilot(r,e,b,L)[0] & (v-np.exp(b)*u*u>1.645*sigma)
s.R=1000
rows=[];L=200000;L0=L//5;L1=L-L0
for seed in range(10):
 rng=np.random.default_rng(315060+seed)
 for i,args in enumerate(itertools.product([550,950],[35,75],[900,1490],['none','LN','GG'],[.35,1.25])):
  A=s.channel(*args,seed=906+seed)[0]
  C=s.channel(*args[:-1],1.6-args[-1],seed=906+seed)[0]
  for e,b in [(1.,0.),(.6,.012)]:
   for B in [A,C]:
    def raw(T,n,f):return s.rates(T,n,f,e,b,1,rng)
    x=raw(A,L0,.5);flag=decision(x,e,b,L)
    y=raw(B,L1,.5);z=raw(B,L1,1)[:,0];w=raw(A,L0,1)[:,0]
    I=s.single(s.corrected(.2*w+.8*z,b),e)
    M=s.estimate(s.corrected(.2*x+.8*y,b),e)
    G=np.where(flag,s.estimate(s.corrected(y,b),e),s.single(s.corrected(z,b),e))
    pooled=np.where(flag,M,.2*s.estimate(s.corrected(x,b),e)+.8*s.single(s.corrected(z,b),e))
    target=.2*A.mean()+.8*B.mean()
    rows.append(dict(seed=seed,case=i,e=e,change=int(B is C),**dict(zip(['I','M','guard','pooled'],abs(np.array([I,M,G,pooled])-target).mean(1)))))
s.export('drift',rows)
for e in [1,.6]:
 for c in [0,1]:
  a=[z for z in rows if z['e']==e and z['change']==c]
  print(e,c,[float(np.mean([z[k] for z in a])) for k in ['I','M','guard','pooled']])
