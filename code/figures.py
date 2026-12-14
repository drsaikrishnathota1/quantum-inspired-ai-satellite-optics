import numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
from matplotlib.ticker import ScalarFormatter
D=np.genfromtxt('matched.csv',delimiter=',',skip_header=1)
plt.rcParams.update({'font.size':9.5,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.titleweight':'bold','axes.titlelocation':'left','axes.labelcolor':'#193755','axes.titlecolor':'#193755'})
def save(f,n):
 for ext in ['pdf','png']:f.savefig('../Figure'+str(n)+'.'+ext,dpi=600)
f,ax=plt.subplots(1,2,figsize=(7.4,3.15),layout='constrained',sharey=True)
for i,(a,t) in enumerate(zip(ax,np.split(D,2))):
 x=t[:,1]
 a.axvspan(*x[[8,9] if i==0 else [2,3]],color='#dce6ed')
 for j,(name,style,color) in enumerate(zip(['One level · inversion','One level · midpoint','Two levels · midpoint'],['o-','^--','s-'],['#bd4b19','#687284','#006a72'])):
  a.loglog(x,t[:,2+j],style,color=color,label=name,mfc='white',ms=4,lw=1.6)
 a.set(title=['a   Gaussian aperture','b   Two-state fading'][i],xlabel='Half the total gates, N',ylim=(.003,.11))
 a.set_yticks([.003,.005,.01,.02,.05,.1],['0.003','0.005','0.01','0.02','0.05','0.10']);a.grid(alpha=.18)
ax[0].set_ylabel('Mean absolute error')
f.legend(*ax[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
save(f,1)
f,ax=plt.subplots(1,2,figsize=(7.4,3.18),layout='constrained',sharey=True)
for i,(a,n) in enumerate(zip(ax,[10000,100000])):
 z=np.load('map%d.npy'%n);print(z.min(),z.max(),(z>0).sum())
 im=a.pcolormesh(np.linspace(.2,1.2,21),np.linspace(.05,.6,21),z,shading='nearest',cmap='RdBu',norm=SymLogNorm(.002,vmin=-.08,vmax=.08))
 a.contour(np.linspace(.2,1.2,21),np.linspace(.05,.6,21),z,levels=[0],colors='k',linewidths=.95)
 a.set(title=['a   N = 10,000','b   N = 100,000'][i],xlabel='Aperture radius / beam radius')
ax[0].set_ylabel('RMS jitter per axis / beam radius')
cb=f.colorbar(im,ax=ax,ticks=[-.05,-.01,-.002,0,.002,.01,.05],format='%g');cb.set_label('MAE gain from two levels')
save(f,2)
