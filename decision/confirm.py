from select_probe import *
def guarded(raw,e,b,L):
 # Recompute the one-sided screen
 u,v=raw.T;c=np.exp(b)
 sigma=np.sqrt((v*(1-v)+4*u*u*c*c*u*(1-u))/(L//10))
 return pilot(raw,e,b,L)[0] & (v-c*u*u>1.645*sigma)
s.R=1000
rows=[]
for name,axes in [('original',([500,1000],[30,80],[850,1550],['none','LN','GG'],[.2,1.5])),('additional',([650,850],[40,65],[980,1310],['none','LN','GG'],[.5,1.])),('new',([550,950],[35,75],[900,1490],['none','LN','GG'],[.35,1.25]))]:
 for seed in range(10):
  rng=np.random.default_rng(18050+seed)
  for i,p in enumerate(itertools.product(*axes)):
   T=s.channel(*p,seed=906+seed)[0];y=T.mean()
   for e,b in [(1.,0.),(.6,.012)]:
    for L in [4000,40000,200000]:
     def obs(G,f):return s.rates(T,G,f,e,b,1,rng)
     def I(G):return s.single(s.corrected(obs(G,1)[:,0],b),e)
     def M(G):return s.estimate(s.corrected(obs(G,.5),b),e)
     r=obs(L//5,.5);flag=guarded(r,e,b,L);plain,old=pilot(r,e,b,L)
     iv=I(4*L//5);mv=M(4*L//5)
     z=[I(L),M(L),np.where(flag,mv,iv),np.where(old,mv,iv),np.where(plain,mv,iv),iv,mv]
     rows.append(dict(group=name,seed=seed,case=i,e=e,L=L,two=flag.mean(),**dict(zip(['I','M','guard','prior','plain','I80','M80'],abs(np.array(z)-y).mean(1)))))
s.export('confirmation',rows)
out=[]
for name,e,L in dict.fromkeys((r['group'],r['e'],r['L']) for r in rows):
 a=[r for r in rows if (r['group'],r['e'],r['L'])==(name,e,L)]
 z=dict(group=name,e=e,L=L)
 def arr(k):return np.array([v[k] for v in a]).reshape(10,48).mean(1)
 for k in list(a[0])[5:]:
  v=arr(k);z[k]=v.mean()
  if k=='two': continue
  d=v-arr('guard')
  z[k+'_gain']=d.mean();z[k+'_half']=t.ppf(.975,9)*d.std(ddof=1)/np.sqrt(10)
 out.append(z)
 print(name,e,L,*[round(z[k]*1000,4) for k in ['I','M','guard','prior','plain','two']])
s.export('validation',out)
