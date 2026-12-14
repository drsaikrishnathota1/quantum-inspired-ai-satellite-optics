import numpy as np,csv
from stress import limits,channel,estimate
from scipy.integrate import quad
from scipy.special import i0e
from scipy.stats import ncx2
def read(f):
 with open(f+'.csv') as file:return list(csv.DictReader(file))
g=read('geometry');data=read('stress');cases=read('cases')
assert len(g)==48 and len(data)==54 and len(cases)==432
for row in data:
 vals=[float(z[row['method']]) for z in cases if all(row[key]==z[key] for key in ('L','eff','B'))]
 assert len(vals)==48 and abs(np.mean(vals)-float(row['MAE']))<1e-10
 assert .95<float(row['coverage'])<=1
for s in [.6,.9/1.75,.9/1.25,1,1.2]:
 for args in g:
  T,_=channel(int(args['km']),int(args['degrees']),int(args['nm']),args['model'],float(args['urad']))
  m,n=[np.exp(-k*s*T).mean() for k in [1,2]]
  lo,hi=limits(m,n,s)
  assert lo-1e-9<=T.mean()<=hi+1e-9
for w in [.25,.5,.75]:
 s=1.5/(2-w)
 assert np.isclose(w*s+(1-w)*2*s,1.5)
for r in [.1,.5,1]:
 for b in [0.,.5,1]:
  integral=quad(lambda u:4*u*np.exp(-2*(u-b)**2)*i0e(4*u*b),0,r)[0]
  assert abs(ncx2.cdf(4*r*r,2,4*b*b)-integral)<1e-10
print('All case means, interval coverage summaries, 240 exact-moment bounds, allocation budgets and nine radial integrals passed.')
for B in ('1','20'):
 for k in ('linear','RBF','1','4'):
  def stats(f,key):
   v=[float(t[key]) for t in read(f) if t['kernel']==k and t['B']==B]
   assert len(v)==10
   return np.array(v)
  a=stats('kernels','MAE')
  print(B,k,a.mean(),a.std(ddof=1),np.median(stats('timings','seconds')))
