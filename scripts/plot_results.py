"""Render the broad-cohort refit table, paired test comparison, and separate training diagnostic."""
from pathlib import Path
import csv, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'results'
DEST=ROOT/'figures'
DEST.mkdir(parents=True,exist_ok=True)
def read(path):
    with Path(path).open() as f: return list(csv.DictReader(f))
def save(fig,name):
    for ext in ('png',):
        fig.savefig(DEST/f'{name}.{ext}',dpi=320,facecolor='white')
    plt.close(fig)
def pct(x): return f'{100*float(x):.2f}%'
def signed(v,n):return f'{float(v):+.{n}f}'.replace('-','−')
def label(fig,x,y,s,sz=10,color=None,**kw):
    return fig.text(x,y,s,fontsize=sz,color=color or ink,va='center',**kw)
def hline(fig,x1,x2,y,color,lw=.65):
    fig.add_artist(Line2D([x1,x2],[y,y],color=color,lw=lw,transform=fig.transFigure))
def style(ax):
    ax.spines[['right','top','left']].set_visible(False)
    ax.spines['bottom'].set_color('#A3AFB8')
    ax.tick_params(colors=muted,labelsize=9,length=3,width=.6)
    ax.set_axisbelow(True)
ink='#192F40'; muted='#415765'; rule='#C9D3D8'; pale='#E0E7EA'; accent='#066B70'; loss='#8D482D'
plt.rcParams.update({'font.family':'DejaVu Sans','axes.labelcolor':ink,'text.color':ink,'font.size':10,'svg.fonttype':'none','axes.unicode_minus':True})
s={x['model']:x for x in read(D/'summary.csv')}
p=next(r for r in read(D/'paired.csv') if r['model']=='spurs_adjusted')
b,a=s['spurs'],s['spurs_adjusted']
sets={(r['parent'],r['method']):set(r['edits'].split()) for r in read(D/'test-picks.csv')}
pars=[r['parent'] for r in read(ROOT/'data'/'parents.csv') if r['split']=='test']
assert len(pars)==22 and sum(len(sets[n,'spurs_adjusted']-sets[n,'spurs']) for n in pars)==3
# Compare both endpoints within each test protein. The CIs are paired on proteins.
pp={(r['parent'],r['method']):r for r in read(D/'per-parent.csv')}
specs=[('hit_rate',100.,6.1,[-6,-3,0,3,6],0,2,'A   Stabilizing hit rate','Percentage points'),
       ('mean_gain',1.,.082,[-.08,-.04,0,.04,.08],2,4,'B   Mean stability gain','kcal/mol')]
diffs={k:np.array([scale*(float(pp[n,'spurs_adjusted'][k])-float(pp[n,'spurs'][k])) for n in pars]) for k,scale,*_ in specs}
changed=[n for n in pars if sets[n,'spurs_adjusted']!=sets[n,'spurs']]
unchanged=[n for n in pars if n not in changed]
assert len(changed)==3 and all(abs(d[pars.index(n)]) < 1e-12 for d in diffs.values() for n in unchanged)
changed.sort(key=lambda n:-diffs['hit_rate'][pars.index(n)])
names=[*changed,None]; ys=[4,3.06,2.12,1.18]
idx=np.random.default_rng(279).integers(len(pars),size=(10000,len(pars)))
fig=plt.figure(figsize=(8.35,4.65))
label(fig,.04,.93,'Figure 1. Adding the rules changed 3 of 440 test picks',15,weight='bold')
label(fig,.04,.85,'Both panels compare SPURS + rules with SPURS alone on the same 22 proteins.',10,muted)
bottom,height=.235,.465
ymin,ymax=-.47,4.43
def row_y(y):return bottom+height*(y-ymin)/(ymax-ymin)
for n,y in zip(names,ys):
    label(fig,.04,row_y(y),n.removesuffix('.pdb') if n else f'Other {len(unchanged)} proteins',9.8)
label(fig,.04,row_y(0),'All 22 proteins',10,weight='bold')
hline(fig,.04,.965,row_y(.61),rule)
for x0,(key,scale,limit,ticks,tprec,nprec,title,units) in zip([.248,.643],specs):
    ax=fig.add_axes([x0,bottom,.31,height]);style(ax)
    ax.set(xlim=(-limit,limit),ylim=(ymin,ymax),yticks=[],xticks=ticks)
    ax.tick_params(axis='x',labelsize=8)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_,dec=tprec:signed(v,dec) if v else '0'))
    ax.grid(axis='x',color=pale,lw=.65)
    ax.axvline(0,color='#71848c',lw=.95)
    label(fig,x0,.758,title,10.8,weight='bold')
    for n,y in zip(names,ys):
        v=diffs[key][pars.index(n)] if n else 0.
        c=accent if v>0 else loss if v<0 else muted
        ax.plot([0,v],[y,y],lw=1.55,color=c)
        ax.scatter(v,y,s=45,facecolors=c,edgecolors='white',linewidth=.65,zorder=4)
    mean,lo,hi=[scale*float(p[key+'_'+k]) for k in ('diff','lo','hi')]
    assert np.allclose([mean,lo,hi],[diffs[key].mean(),*np.quantile(diffs[key][idx].mean(axis=1),[.025,.975])],rtol=0,atol=1e-10)
    ax.errorbar(mean,0,xerr=[[mean-lo],[hi-mean]],fmt='o',color=ink,markersize=5.1,lw=1.7,capsize=4,zorder=5)
    ax.set_xlabel(units,fontsize=8.8,labelpad=3)
    label(fig,x0+.155,.112,f'{signed(mean,nprec)} [{signed(lo,nprec)}, {signed(hi,nprec)}]',9.5,ha='center',weight='bold')
label(fig,.04,.112,'Mean [95% CI]',9.1,weight='bold')
label(fig,.04,.04,'Positive values favor SPURS + rules. Error bars show paired 95% intervals from 10,000 protein-level bootstrap resamples.',8,muted)
save(fig,'figure-1-paired-test-results')

# The explanatory study has a different cohort and endpoint from the top-20 experiment.
diag=read(D/'helix-propensity-check.csv')
n=len(diag); k=sum(int(r['sites']) for r in diag)
x=np.array([float(r['observed_gain']) for r in diag]);y=np.array([float(r['predicted_gain']) for r in diag]); assert (n,k)==(183,749)
fig=plt.figure(figsize=(7.5,4.8))
label(fig,.045,.92,'Figure 2. SPURS reflected the helix-interior preference',14.5,weight='bold')
label(fig,.045,.84,f'Training analysis of one rule  ·  {k} exposed helix-interior sites across {n} proteins',9.6,muted)
ax=fig.add_axes([.105,.20,.46,.55]); ax.set_aspect('equal',adjustable='box')
style(ax);ax.spines['left'].set_visible(True);ax.spines['left'].set_color('#A3AFB8')
ax.set(xlim=(-.20,1.00),ylim=(-.20,1.00),xticks=[0,.3,.6,.9],yticks=[0,.3,.6,.9])
ax.grid(color=pale,lw=.6)
ax.plot([-.2,1],[-.2,1],color='#647785',lw=.95,ls='--',zorder=1)
ax.scatter(x,y,s=17,facecolors='#337D82',alpha=.48,edgecolors='none',zorder=3)
ax.scatter(np.mean(x),np.mean(y),marker='D',s=47,facecolors=ink,edgecolors='white',linewidths=.9,zorder=5)
ax.set_xlabel('Measured advantage (kcal/mol)',fontsize=9);ax.set_ylabel('Predicted advantage (kcal/mol)',fontsize=9)
label(fig,.58,.69,'Average advantage',12,weight='bold')
label(fig,.58,.605,'Measured',10,muted);label(fig,.925,.605,signed(x.mean(),3),12,ha='right',weight='bold')
label(fig,.58,.536,'SPURS prediction',10,muted);label(fig,.925,.536,signed(y.mean(),3),12,ha='right',weight='bold')
hline(fig,.58,.93,.488,rule)
label(fig,.58,.425,'One dot per protein.',9.4)
label(fig,.58,.36,'Diamond = mean across proteins.',9.0)
label(fig,.58,.295,'Dashed line = exact agreement.',9.0)
label(fig,.045,.090,'Advantage is the mean stability gain of rule-favored edits minus that of other edits at the same site.',8.2,muted)
label(fig,.045,.047,'Site differences were averaged within each protein. This comparison uses training proteins only.',8.2,muted)
save(fig,'figure-2-training-helix-propensity')
