"""Summaries and paired comparisons, retaining dataset-specific metrics."""
import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np

def main():
 p=argparse.ArgumentParser(); p.add_argument('out'); a=p.parse_args(); root=Path(a.out); rows=pd.read_json(root/'cases.jsonl',lines=True); keys=['model','dataset','kind','severity','method']; agg=rows.groupby(keys,dropna=False).agg(MASE=('MASE','mean'),MAE=('MAE','mean'),CRPS=('CRPS','mean'),coverage80=('coverage80','mean'),width80=('width80','mean'),interval_score80=('interval_score80','mean'),pinball=('pinball','sum'),absolute_target=('absolute_target','sum'),n=('id','size'),seconds=('seconds','sum')).reset_index(); agg['WQL']=agg.pinball/agg.absolute_target.replace(0,np.nan); agg.to_csv(root/'summary.csv',index=False)
 paired_keys=['model','dataset','id','kind','severity','repeat']; base=rows[rows.method=='raw'][paired_keys+['MASE','CRPS','interval_score80']]; merged=rows.merge(base,on=paired_keys,suffixes=('','_raw'),validate='many_to_one');
 for metric in ['MASE','CRPS','interval_score80']: merged['delta_'+metric]=merged[metric]-merged[metric+'_raw']
 merged.to_csv(root/'paired.csv',index=False); ds=merged.groupby(keys)[['delta_MASE','delta_CRPS','delta_interval_score80']].mean().reset_index(); ds.to_csv(root/'paired_summary.csv',index=False); print(ds.to_string(index=False))
 try:
  import matplotlib.pyplot as plt
  for model in rows.model.unique():
   for kind in rows.kind.unique():
    if kind=='clean': continue
    # Dataset-balanced relative CRPS; clean anchor is not inserted to avoid different scenario weighting.
    z=agg[(agg.model==model)&(agg.kind==kind)].copy(); raw=z[z.method=='raw'][['dataset','severity','CRPS']].rename(columns={'CRPS':'raw'}); z=z.merge(raw,on=['dataset','severity']); z['ratio']=z.CRPS/z.raw.replace(0,np.nan); fig,ax=plt.subplots(figsize=(7,4))
    for method,g in z.groupby('method'): gg=g.groupby('severity').ratio.mean(); ax.plot(gg.index,gg.values,marker='o',label=method)
    ax.axhline(1,color='gray',ls='--');ax.set(xlabel='Severity',ylabel='Mean dataset-relative CRPS vs raw',title=f'{model}: {kind}');ax.legend(fontsize=8,ncol=2);fig.tight_layout();fig.savefig(root/f'{model.replace("/","_")}_{kind}.png',dpi=150);plt.close(fig)
   # Example intervals; one matched case per dataset and condition.
  for file in (root/'examples').glob('*.npz'):
   with np.load(file) as e:
    if str(e['method']) not in ['raw','linear','impute','smooth']: continue
    hist=e['history']; obs=e['observed']; y=e['target']; q=np.quantile(e['samples'],[.1,.5,.9],axis=0); t=np.arange(-len(hist),0); h=np.arange(len(y)); fig,ax=plt.subplots(figsize=(8,3.8)); ax.plot(t,hist,label='reference history',alpha=.55);ax.plot(t,obs,label='observed context',alpha=.7);ax.plot(h,y,label='actual future');ax.plot(h,q[1],label='forecast median');ax.fill_between(h,q[0],q[2],alpha=.22,label='80% interval');ax.axvline(-.5,color='gray',ls='--');ax.set_title(f"{e['model']} | {e['dataset']} | {e['kind']} | {e['method']}");ax.legend(fontsize=7,ncol=2);fig.tight_layout();fig.savefig(root/f'forecast_{file.stem}.png',dpi=150);plt.close(fig)
 except ImportError: pass
if __name__=='__main__':main()
