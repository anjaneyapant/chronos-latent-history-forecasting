from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path(__file__).resolve().parents[1]
ROOT=BASE/"analysis"/"generated"
(ROOT/"tables").mkdir(parents=True,exist_ok=True)
(ROOT/"figures").mkdir(parents=True,exist_ok=True)
main=pd.read_json(BASE/'results/main_public/cases.jsonl',lines=True)
abl=pd.read_json(BASE/'results/ablation/cases.jsonl',lines=True)
metrics=['MASE','CRPS','pinball','interval_score80']
labels={'raw':'Raw','linear':'Linear','impute':'Impute','smooth':'Smooth','public':'Public','real':'Real','mixed':'Mixed','synthetic':'Synthetic','exchange_rate':'Exchange rate','monash_weather':'Weather','ercot':'ERCOT','monash_nn5_weekly':'NN5 weekly','monash_tourism_monthly':'Tourism monthly','block':'Block missing','missing':'Random missing','noise':'Noise','outlier':'Outliers','clean':'No injection'}
order=['raw','linear','impute','smooth']
models=['public','real','mixed','synthetic']
def group(d): return d.groupby(['model','dataset','kind','severity','method'])[metrics+['coverage80','absolute_target','width80']].mean().reset_index()
def ratios(d,anchor='raw'):
 g=group(d)
 keys=['model','dataset','kind','severity']
 r=g.merge(g[g.method==anchor][keys+metrics],on=keys,suffixes=('','_raw'),validate='many_to_one')
 for m in metrics:r[m]=r[m]/r[m+'_raw']
 return r
def geom(d,keys): return np.exp(np.log(d[metrics]).groupby([d[k] for k in keys]).mean())
def write(name,rows):
 (ROOT/'tables'/f'{name}.tex').write_text('\n'.join(' & '.join(map(str,row))+r' \\' for row in rows)+'\n')
def fmt(x):return f'{x:.3f}'
def pct(x):return f'{100*x:.1f}'
def row(l,values):return [l]+[fmt(x) for x in values]
r=ratios(main); c=r[r.kind!='clean']; clean=r[r.kind=='clean']
g=geom(c,['method']); cover=c.groupby('method').coverage80.mean(); clean_g=geom(clean,['method']); clean_cov=clean.groupby('method').coverage80.mean()
write('main_methods',[row(labels[m],g.loc[m])+[pct(cover[m])] for m in order])
write('clean_methods',[row(labels[m],clean_g.loc[m])+[pct(clean_cov[m])] for m in order])
raw=group(main).query("method=='raw'")
def degrade(d):
 raw=group(d).query("method=='raw'")
 keys=['model','dataset']
 a=raw[raw.kind!='clean'].merge(raw[raw.kind=='clean'][keys+metrics],on=keys,suffixes=('','_clean'))
 for m in metrics:a[m]/=a[m+'_clean']
 return a
deg=degrade(main); z=geom(deg,['kind','severity'])
write('degradation',[row(f'{labels[k]} ({s:g})',z.loc[k,s]) for k,s in z.index])
ds=geom(c.query("method=='impute'"),['dataset']); cv=c.query("method=='impute'").groupby('dataset').coverage80.mean(); rawcv=c.query("method=='raw'").groupby('dataset').coverage80.mean()
write('by_dataset',[row(labels[k],ds.loc[k])+[pct(rawcv[k]),pct(cv[k])] for k in ds.index])
kd=geom(c.query("method=='impute'"),['kind'])
write('by_kind',[row(labels[k],kd.loc[k]) for k in kd.index])
rawabl=group(abl).query("method=='raw' and kind=='clean'")
bas=rawabl.merge(rawabl.query("model=='public'")[['dataset']+metrics],on='dataset',suffixes=('','_public'))
for m in metrics:bas[m]/=bas[m+'_public']
base=geom(bas,['model']); degab=geom(degrade(abl),['model'])
write('ablation_baseline',[row(labels[m],base.loc[m])+[pct(rawabl.query('model==@m').coverage80.mean())] for m in models])
write('ablation_degrade',[row(labels[m],degab.loc[m]) for m in models])
ra=ratios(abl); ca=ra.query("kind!='clean'"); ga=geom(ca,['model','method'])
write('ablation_methods',[row(labels[m]+' / '+labels[k],ga.loc[m,k])+[pct(ca.query('model==@m and method==@k').coverage80.mean())] for m in models for k in ['raw','impute','smooth']])
ka=geom(ca.query("method=='impute'"),['model','kind'])
write('ablation_kind',[[labels[m]]+[pct(1-ka.loc[m,k]['CRPS']) for k in ['outlier','noise','missing','block']] for m in models])
# absolute clean scores, main dataset-level metrics (WQL on pooled targets)
write('absolute_clean',[[labels[x.dataset],fmt(x.MASE),f'{x.CRPS:.5g}',fmt(x.pinball/x.absolute_target),pct(x.coverage80)] for x in raw.query("kind=='clean'").itertuples()])
# bootstrap matched ids across scenario/repeat/method/model: resample within each dataset.
def bootstrap(d,model,method,seed=42,B=10000):
 q=d[d.model.eq(model)&d.kind.ne('clean')&d.method.isin(['raw',method])]
 p=q.pivot(index=['dataset','id'],columns=['kind','severity','repeat','method'],values=metrics)
 # average repeat after resampling cases; all shared ids per dataset
 rg=np.random.default_rng(seed); per=[]
 for ds in p.index.levels[0]:
  v=p.loc[ds]; idx=rg.integers(0,len(v),size=(B,len(v)))
  agg=v.to_numpy()[idx].mean(axis=1)
  out=[]
  for m in metrics:
   a=[]
   for k,s in q[['kind','severity']].drop_duplicates().itertuples(index=False,name=None):
    left=[i for i,k0 in enumerate(v.columns) if k0[0]==m and k0[1]==k and k0[2]==s and k0[4]==method]
    right=[i for i,k0 in enumerate(v.columns) if k0[0]==m and k0[1]==k and k0[2]==s and k0[4]=='raw']
    a.append(np.log(agg[:,left].mean(axis=1)/agg[:,right].mean(axis=1)))
   out.append(np.mean(a,axis=0))
  per.append(out)
 return np.quantile(np.exp(np.mean(per,axis=0)),[.025,.975],axis=1).T
bmain={k:bootstrap(main,'public',k) for k in ['linear','impute','smooth']}
bab={m:bootstrap(abl,m,'impute') for m in models}
write('bootstrap_main',[[labels[k]]+[f'{x[0]:.3f}--{x[1]:.3f}' for x in bmain[k]] for k in bmain])
write('bootstrap_ablation',[[labels[k]]+[f'{x[0]:.3f}--{x[1]:.3f}' for x in bab[k]] for k in bab])
print('main',g.round(4)); print('ablation',ga.round(4));print('main CI',bmain);print('abl CI',bab)
# useful compact plots on common relative scales
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140})
fig,ax=plt.subplots(figsize=(7.5,4.2),layout='constrained')
for k in ['outlier','noise','missing','block']:
 vals=z.loc[k]; ax.plot([0,1,2],[1,*vals.CRPS],marker='o',label=labels[k])
ax.axhline(1,color='gray',ls='--');ax.set_xticks([0,1,2],['No injection','Low','High']);ax.set_ylabel('CRPS ratio to no injection');ax.legend(ncol=2,frameon=False);ax.grid(axis='y',alpha=.2);fig.savefig(ROOT/'figures/degradation.png',dpi=200);plt.close(fig)
fig,ax=plt.subplots(figsize=(7.4,4.3),layout='constrained'); xx=np.arange(len(order)); ww=.24
for i,m in enumerate(['MASE','CRPS','pinball']):ax.bar(xx+(i-1)*ww,g.loc[order,m],ww,label={'pinball':'WQL'}.get(m,m))
ax.axhline(1,color='black',ls='--',lw=1);ax.set_xticks(xx,[labels[k] for k in order],rotation=25,ha='right');ax.set_ylabel('Error ratio to matched raw forecasts');ax.legend(ncol=3,frameon=False);ax.grid(axis='y',alpha=.15);fig.savefig(ROOT/'figures/main_methods.png',dpi=200);plt.close(fig)
fig,ax=plt.subplots(figsize=(7.2,3.8),layout='constrained'); vals=np.array([[100*(1-ka.loc[m,k]['CRPS']) for k in ['outlier','noise','missing','block']] for m in models]); im=ax.imshow(vals,cmap='RdYlGn',vmin=-10,vmax=40,aspect='auto')
for i in range(4):
 for j in range(4):ax.text(j,i,f'{vals[i,j]:.1f}%',ha='center',va='center')
ax.set_xticks(range(4),['Outliers','Noise','Random missing','Block missing']);ax.set_yticks(range(4),[labels[m] for m in models]);fig.colorbar(im,ax=ax,label='CRPS reduction (%)');fig.savefig(ROOT/'figures/ablation_heatmap.png',dpi=200);plt.close(fig)
