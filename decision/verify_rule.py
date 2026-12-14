from select_probe import *
import csv
rng=np.random.default_rng(887)
for e in [0.6,1.]:
 x=rng.uniform(np.exp(-e),1,(10000,7));w=rng.dirichlet(np.ones(7),size=len(x))
 m=(x*w).sum(1);n=(x*x*w).sum(1)
 lo,hi,q,d=boundary(m,n,e)
 y=-(w*np.log(x)).sum(1)/e;r=(x**1.5*w).sum(1)
 assert np.all(q<=r+1e-12)
 assert np.all(d<=y+np.log(r)/(1.5*e)-np.abs(y-(lo+hi)/2)+1e-12)
 assert np.allclose(d,abs(lo+np.log(q)/(1.5*e))-np.abs(lo-(lo+hi)/2),atol=1e-10)
 for j in range(50):
  N=40;b=.012
  vals=np.arange(N+1)/N*np.exp(b)
  mat=sum(s.limits(vals[:,None],vals[None,:],e))/2
  assert (np.diff(mat,axis=0)<=1e-10).all() and (np.diff(mat,axis=1)>=-1e-10).all()
  f=lambda z:binom.pmf(np.arange(N+1),N,z*np.exp(-b))
  risk=f(m[j])@abs(mat-y[j])@f(n[j])
  pred=s.single(np.arange(2*N+1)/(2*N)*np.exp(b),e)
  direct=binom.pmf(np.arange(2*N+1),2*N,r[j]*np.exp(-b))@abs(pred-y[j])
  assert certificate(m[j],n[j],e,b,2*N,12)<direct-risk+1e-10
print('20000 moment checks, 100 exact finite-risk enumerations passed.')
v=list(csv.DictReader(open('validation.csv')))
assert len(v)==18
for z in v:
 if z['group']=='new':
  print(z['e'],z['L'],[(k,round(100*(1-float(z['guard'])/float(z[k])),2),float(z[k+'_gain']),float(z[k+'_half'])) for k in ['I','M','prior']])
