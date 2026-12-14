import numpy as np,csv
from scipy.special import roots_laguerre
from scipy.stats import ncx2
exec(open('study.py').read().split('X,y=aperture')[0])
C=np.load('channels.npz')
x,w=roots_laguerre(96)
r,j=np.meshgrid(np.linspace(.2,1.2,21),np.linspace(.05,.6,21))
T=ncx2.cdf(4*r.reshape(-1,1)**2,2,8*j.reshape(-1,1)**2*x)
p=rng.uniform(.05,.95,441);a=rng.uniform(0,.4,441);b=rng.uniform(.6,1,441)
assert np.allclose(p*a+(1-p)*b,C['mean2'])
rng=np.random.default_rng(20261214)
rows=[]
for tag,M,y,q in [('Aperture',C['aperture'],C['mean'],np.exp(-1.5*T)@w),('Two-state',C['two_state'],C['mean2'],p*np.exp(-1.5*a)+(1-p)*np.exp(-1.5*b))]:
 for N in np.rint(np.logspace(2,5,13)).astype(int):
  R=rng.binomial(N,M,(500,441,2))/N
  z=rng.binomial(2*N,q,(500,441))/(2*N)
  z=np.maximum(z,np.exp(-1.5))
  inv=-np.log(z)/1.5
  mid=(inv+(1-z)/(1-np.exp(-1.5)))/2
  two=(sum(bounds(R.reshape(-1,2)))/2).reshape(inv.shape)
  E=abs(np.array([inv,mid,two])-y)
  diff=E[0]-E[2];v=diff.mean(1);se=v.std(ddof=1)/np.sqrt(len(v))
  m,n=R.transpose(2,0,1);A=np.exp(-1)
  rows.append([tag,N,*E.mean((1,2)),v.mean(),se,(diff.mean(0)>0).mean(),((n<m*m)|(n>(1+A)*m-A)).mean()])
  if N in [10000,100000] and tag=='Aperture':np.save('map%d.npy'%N,diff.mean(0).reshape(21,21))
with open('matched.csv','w',newline='') as f:
 c=csv.writer(f);c.writerow('family N inversion single_mid two_mid gain gain_se win_fraction infeasible'.split());c.writerows(rows)
