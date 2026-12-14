import numpy as np,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
C=np.load('channels.npz');P=np.load('predictions.npz')
rng=np.random.default_rng(217)
B=[100,1000,10000,100000]
colors=['#637586','#b84b15','#15477b','#008375']
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
def save(f,n):
 for ext in ['pdf','png']:f.savefig('Diagnostic'+str(n)+'.'+ext,dpi=600)
f,ax=plt.subplots(1,2,figsize=(6.7,2.18),layout='constrained')
for i,(t,key,label) in enumerate([('aperture','mean','A   Gaussian aperture'),('two_state','mean2','B   Two-state fading')]):
 m,n=C[t].T;y=C[key];a=np.exp(-1)
 def v(u):
  x=(n-u*m)/(m-u);p=(m-x)/(u-x)
  return -p*np.log(u)-(1-p)*np.log(x)
 assert (v(1)<=y+1e-10).all() and (v(a)>=y-1e-10).all()
 for z,c,l in [((1-m)/(1-a)+np.log(m),colors[0],'One probe'),(v(a)-v(1),colors[1],'Two probes')]:
  ax[i].scatter(y,z,s=4,color=c,label=l)
 ax[i].set(title=label,xlabel='Mean transmission',ylim=(-.01,.27),xlim=(0,1))
ax[0].set_ylabel('Feasible width');ax[1].legend(frameon=False,fontsize=7,loc='upper right',ncol=2)
save(f,1)
f,ax=plt.subplots(1,2,figsize=(6.7,2.65),layout='constrained')
out=[]
for i,(tag,t,key) in enumerate([('Aperture','aperture','mean'),('Two-state','two_state','mean2')]):
 truth=np.tile(C[key],50);vals=[]
 for N in B:
  q=rng.binomial(3*N,np.tile(C[t][:,0],50))/(3*N)
  pred=np.vstack([-np.log(np.clip(q,np.exp(-1),1)),P[tag+str(N)][1:]])
  e=abs(pred-truth).reshape(4,50,-1).mean(2)
  vals.append(e.mean(1));diff=e[3]-e[2]
  out.append([tag,N,*e.mean(1),diff.mean(),diff.std(ddof=1)/np.sqrt(50)])
  print(tag,N,np.round(e.mean(1),6))
 for j,l in enumerate(['Inversion (3N)','Midpoint','Gaussian','Fidelity']):
  ax[i].loglog(B,np.array(vals)[:,j],['o-','s--','D-','x:'][j],label=l,color=colors[j],ms=5 if j!=2 else 6,mfc='none',lw=1.4)
 ax[i].set(ylim=(.002,.12),title=['A   Gaussian aperture','B   Two-state fading'][i],xlabel='Gates per level, N')
 ax[i].grid(alpha=.2)
ax[0].set_ylabel('Mean absolute error')
f.legend(*ax[0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False,fontsize=8)
save(f,2)
with open('comparison.csv','w',newline='') as file:
 w=csv.writer(file);w.writerow('channel N inversion3N midpoint Gaussian fidelity difference paired_MCSE'.split());w.writerows(out)
