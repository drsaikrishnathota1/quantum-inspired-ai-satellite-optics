import numpy as np,csv
from scipy.optimize import linprog
from scipy.special import i0e
from scipy.integrate import quad
C=np.load('channels.npz');P=np.load('predictions.npz')
rng=np.random.default_rng(217)
for z in csv.DictReader(open('comparison.csv')):
 N=int(z['N']);tag=z['channel'];t,key=('aperture','mean') if tag=='Aperture' else ('two_state','mean2')
 q=rng.binomial(3*N,np.tile(C[t][:,0],50))/(3*N)
 est=np.vstack([-np.log(np.clip(q,np.exp(-1),1)),P[tag+str(N)][1:]])
 err=np.abs(est.reshape(4,50,441)-C[key]).mean(2)
 np.testing.assert_allclose(err.mean(1),[float(z[k]) for k in ['inversion3N','midpoint','Gaussian','fidelity']],atol=1e-12)
 assert abs(float(z['difference']))<.00015
 np.testing.assert_allclose((err[3]-err[2]).std(ddof=1)/np.sqrt(50),float(z['paired_MCSE']))
# Direct radial Gaussian integral for three representative channels
for i in (0,220,440):
 r=np.linspace(.2,1.2,21)[i%21];j=np.linspace(.05,.6,21)[i//21]
 def transmission(z):
  b=j*np.sqrt(2*z)
  return quad(lambda u:4*u*np.exp(-2*(u-b)**2)*i0e(4*u*b),0,r)[0]
 for s in [1,2]:
  ref=quad(lambda z:np.exp(-z-s*transmission(z)),0,45)[0]
  assert abs(ref-C['aperture'][i,s-1])<1e-8
# Check both bounds against a finite-grid moment program.
for m,n in C['two_state'][::55]:
 grid=np.linspace(0,1,5001)
 for u,sign in [(1,1),(np.exp(-1),-1)]:
  v=(n-u*m)/(m-u);w=(m-v)/(u-v)
  exact=-w*np.log(u)-(1-w)*np.log(v)
  lp=linprog(sign*grid,A_eq=np.array([np.ones_like(grid),np.exp(-grid),np.exp(-2*grid)]),b_eq=[1,m,n],method='highs')
  assert lp.success and abs(sign*lp.fun-exact)<1e-6
print('Verified 32 MAEs, paired errors, six radial integrals and 18 moment programs.')
M=np.genfromtxt('matched.csv',delimiter=',',skip_header=1)
assert M.shape==(26,9)
for part,idx in zip(np.split(M,2),[9,3]):
 assert np.allclose(part[:,2]-part[:,4],part[:,5])
 assert np.all(part[:idx,5]<0) and np.all(part[idx:,5]>0)
for i,n,k in [(8,10000,117),(12,100000,214)]:
 z=np.load('map%d.npy'%n)
 assert (z>0).sum()==k and np.isclose(z.mean(),M[i,5])
assert round(100*M[12,5]/M[12,2],1)==57.4
print('Matched budgets, crossover brackets, maps and aggregate reduction verified.')
