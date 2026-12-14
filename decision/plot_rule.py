import csv,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows=list(csv.DictReader(open('validation.csv')))
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,ax=plt.subplots(1,3,figsize=(7.2,2.65),layout='constrained',sharey=True)
for i,a in enumerate(ax):
 for j,(name,col) in enumerate([('Ideal','#096961'),('Loss + background','#b74a16')]):
  v=rows[6*i+3*j:6*i+3*j+3]
  a.bar(np.arange(3)+.34*(j-.5),[1000*float(r['I_gain']) for r in v],.32,yerr=[1000*float(r['I_half']) for r in v],color=col,label=name,capsize=2)
 a.axhline(0,color='black',lw=.8);a.set_xticks(range(3),['4k','40k','200k']);a.set_xlabel('Total gates');a.set_title(['a   Original','b   Additional','c   New grid'][i]);a.set_axisbelow(True);a.grid(axis='y',alpha=.22)
ax[0].set_ylabel('MAE gain over inversion × 1000')
fig.legend(*ax[0].get_legend_handles_labels(),loc='outside lower center',ncol=2,frameon=False)
for ext in ['png','pdf']:fig.savefig('FigureS2.'+ext,dpi=600)
