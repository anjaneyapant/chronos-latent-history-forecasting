from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/"analysis"/"generated"/"diagnostics"
f=pd.read_csv(OUT/'saved_forecasts.csv')
cases=[
 ('main','public','ercot','noise','ERCOT: measurement noise','ercot_noise',72,'smooth'),
 ('main','public','monash_tourism_monthly','outlier','Monthly tourism: sparse outliers','tourism_outlier',72,'smooth'),
 ('ablation','real','ercot','missing','ERCOT: random missingness (real-trained GPT)','ercot_missing',72,'impute'),
 ('ablation','real','monash_nn5_weekly','missing','NN5 weekly: trailing missing observations','nn5_missing',48,'impute')]
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
for exp,model,ds,kind,title,tag,n,compare in cases:
    rows=f.query("experiment==@exp and model==@model and dataset==@ds and kind==@kind and method in ['raw',@compare]").set_index('method')
    raw=np.load(ROOT/rows.loc['raw','file']); comb=np.load(ROOT/rows.loc[compare,'file'])
    hist=raw['history']; obs=raw['observed']; y=raw['target']; x=np.arange(-len(hist),0); t=np.arange(len(y))
    fig,axes=plt.subplots(2,1,figsize=(9,6.1),sharex=True,sharey=True,layout='constrained')
    for ax,method,z in zip(axes,['raw',compare],[raw,comb]):
        q=np.quantile(z['samples'],[.1,.5,.9],axis=0)
        ax.plot(x,hist,color='#64748b',label='Reference history',lw=1.1)
        ax.scatter(x,obs,s=9,color='#ca8a04',alpha=.65,label='Observed context',zorder=3)
        if method==compare: ax.plot(x,np.median(z['processed'],axis=0),color='#0e7490',alpha=.9,lw=1.2,label='Processed context median')
        ax.plot(t,y,color='#151b26',lw=1.7,label='Actual future',zorder=5)
        ax.plot(t,q[1],color='#2563eb',lw=1.7,label='Forecast median')
        ax.fill_between(t,q[0],q[2],color='#60a5fa',alpha=.27,label='80% interval')
        ax.axvline(-.5,color='#64748b',ls='--',lw=1); ax.set_xlim(-n,len(y)-.5)
        ax.set_ylabel('Value'); ax.grid(axis='y',alpha=.17)
        ax.set_title(f"{method.capitalize()}  |  CRPS {rows.loc[method,'CRPS']:.1f}  |  MASE {rows.loc[method,'MASE']:.2f}  |  coverage {rows.loc[method,'coverage80']:.1%}",loc='left')
    axes[-1].set_xlabel('Time steps relative to forecast origin')
    axes[-1].legend(ncol=3,fontsize=8,loc='upper left',bbox_to_anchor=(0,-.20),frameon=False)
    # Limit to plotted segment; unclipped reference, observations, and forecast interval.
    vals=[]
    for z in [raw,comb]:
        vals.extend([z['history'][-n:],z['observed'][-n:],z['target'],np.quantile(z['samples'],[.1,.9],axis=0).ravel(),np.nanmedian(z['processed'][:,-n:],axis=0)])
    v=np.concatenate(vals); lo=np.nanmin(v); hi=np.nanmax(v); pad=(hi-lo)*.06
    axes[0].set_ylim(lo-pad,hi+pad)
    fig.suptitle(f'{title} — {rows.iloc[0]["id"]}',fontsize=13,weight='bold')
    fig.savefig(OUT/f'{tag}.png',dpi=200); plt.close(fig)
