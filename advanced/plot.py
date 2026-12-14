import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv,numpy as np
rows=list(csv.DictReader(open('stress.csv')))
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axs=plt.subplots(1,3,figsize=(8,3.15),layout='constrained',sharey=True)
for i,ax in enumerate(axs):
 for k,l,c,s in zip(['inversion','0.5','0.75','adaptive'],['Inversion','50% low','75% low','Pilot rule'],['#172f55','#c94e23','#027974','#8149a0'],['o-','s--','^-','x:']):
  a=[r for r in rows[i*18:i*18+18] if r['method']==k]
  ax.errorbar([float(r['L']) for r in a],[1000*float(r['MAE']) for r in a],yerr=[1960*float(r['MCSE']) for r in a],fmt=s,label=l,color=c,mfc='white',capsize=2)
 ax.set(xscale='log',yscale='log',xlabel='Total gates',xticks=[4000,40000,200000],xticklabels=['4k','40k','200k'],title=['a  Ideal','b  Loss + noise','c  Block fading'][i])
 ax.grid(alpha=.2);ax.set_yticks([1,2,4,8],['1','2','4','8'])
axs[0].set_ylim(.7,13)
axs[0].set_ylabel('Mean absolute error × 1000')
fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False)
for ext in ['png','pdf']:fig.savefig('FigureS1.'+ext,dpi=600)
