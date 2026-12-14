"""Run from this directory. All photon budgets are gates per probe level."""
import csv
import numpy as np
from scipy.special import hyp1f1,roots_laguerre
from scipy.stats import ncx2
from scipy.linalg import solve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rng=np.random.default_rng(314159)
def bounds(X):
 m,n=X.T
 a=np.exp(-1.)
 m=np.clip(m,a+1e-8,1-1e-8)
 n=np.clip(n,m*m,(1+a)*m-a)
 def end(u):
  v=np.clip((n-u*m)/(m-u),a,1)
  w=(m-v)/(u-v)
  return -(w*np.log(u)+(1-w)*np.log(v))
 return end(1.),end(a)
def kernel(x,y,k,g):
 z=x[:,None,:];t=y[None,:,:]
 if k=='RBF':return np.exp(-g*((z-t)**2).sum(2))
 return np.prod(np.sqrt(z*t)+np.sqrt((1-z)*(1-t)),axis=2)**(2*g)
def beta(n):
 y=rng.uniform(.02,.98,n);c=np.exp(rng.uniform(np.log(.5),np.log(30),n))
 return hyp1f1((y*c)[:,None],c[:,None],np.array([-1.,-2.])),y
def aperture(order):
 x,w=roots_laguerre(order)
 r,j=np.meshgrid(np.linspace(.2,1.2,21),np.linspace(.05,.6,21))
 r,j=r.ravel(),j.ravel()
 t=ncx2.cdf(4*r[:,None]**2,2,8*j[:,None]**2*x)
 y=1-np.exp(-2*r*r/(1+4*j*j))
 assert np.max(abs(t@w-y))<1e-10
 return np.column_stack([np.exp(-i*t)@w for i in [1,2]]),y
if __name__ == '__main__':
 X,y=aperture(96)
 assert np.max(abs(X-aperture(160)[0]))<1e-10
 l,h=bounds(X)
 assert np.all((l<=y+1e-10)&(y<=h+1e-10))
 p=rng.uniform(.05,.95,441);a=rng.uniform(0,.4,441);b=rng.uniform(.6,1,441)
 Z=np.column_stack([p*np.exp(-i*a)+(1-p)*np.exp(-i*b) for i in [1,2]])
 d=p*a+(1-p)*b
 np.savez_compressed('channels.npz',aperture=X,mean=y,two_state=Z,mean2=d)
 budgets=[100,1000,10000,100000]
 names=['Inversion','Midpoint','RBF','Fidelity']
 rows=[];fits=[];allpred={}
 for N in budgets:
  def count(x):return rng.binomial(N,x)/N
  A,Y=beta(500);B,V=beta(1000);A=count(A);B=count(B)
  models=[]
  for k in names[2:]:
   best=np.inf
   for g in [1,4,16,64]:
    K=kernel(A,A,k,g);H=kernel(B,A,k,g)
    for reg in [1e-6,1e-4,.01,1.]:
     coef=solve(K+reg*np.eye(len(A)),Y-Y.mean(),assume_a='pos')
     err=np.mean(abs(np.clip(Y.mean()+H@coef,0,1)-V))
     if err<best:best=err;model=(k,g,reg,coef)
   models.append(model);fits.append([N,*model[:3],best])
  for tag,C,D in [('Aperture',X,y),('Two-state',Z,d)]:
   R=count(np.tile(C,(50,1)));truth=np.tile(D,50)
   pred=[-np.log(np.clip(R[:,0],np.exp(-1),1)),sum(bounds(R))/2]
   for k,g,reg,coef in models:
    pred.append(np.clip(np.concatenate([kernel(U,A,k,g)@coef for U in np.array_split(R,25)])+Y.mean(),0,1))
   allpred[tag+str(N)]=np.array(pred)
   errors=np.array(pred)-truth
   ma=abs(errors).reshape(4,50,-1).mean(2)
   for k,e,m in zip(names,errors,ma):
    rows.append([tag,N,k,m.mean(),np.mean(e**2)**.5,m.std(ddof=1)/np.sqrt(50)])
   print(tag,N,ma.mean(1), 'F-R', (ma[3]-ma[2]).mean(),(ma[3]-ma[2]).std(ddof=1)/np.sqrt(50))
 np.savez_compressed('predictions.npz',**allpred)
 for fn,header,data in [('scores','channel N method MAE RMSE MCSE',rows),('validation','N method scale ridge MAE',fits)]:
  with open(fn+'.csv','w',newline='') as f:
   writer=csv.writer(f);writer.writerow(header.split());writer.writerows(data)
