"""Audit saved NPZs against case rows; no model inference or additional data required."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"analysis"/"generated"/"diagnostics"
OUT.mkdir(parents=True,exist_ok=True)
KEY=['model','dataset','id','kind','severity','repeat','method']
CENTERS=np.linspace(-15,15,4093,dtype=np.float32)
BOUND=np.r_[np.float32(-1e20),(CENTERS[1:]+CENTERS[:-1])/2,np.float32(1e20)]
def scale(x):
    x=np.asarray(x,np.float32); s=np.nanmean(np.abs(x))
    return s if s>0 else np.float32(1)
def tokens(x,s):
    x=np.asarray(x,np.float32)
    return np.where(np.isfinite(x),np.clip(np.searchsorted(BOUND,x/s,side='right')+2,0,4095),0)
def crps(y,paths):
    return np.mean(np.mean(np.abs(paths-y),axis=0)-np.mean((2*np.arange(1,len(paths)+1)-len(paths)-1)[:,None]*np.sort(paths,axis=0),axis=0)/len(paths))
def trailing(x):
    valid=np.flatnonzero(np.isfinite(x))
    return len(x)-1-valid[-1]
rows=[]; forecast=[]; allsc=[]
for name, folder in [('main','results/main_public'),('ablation','results/ablation')]:
    path=ROOT/folder
    # json standard parser preserves original python float representation for hash
    import json
    records=[json.loads(line) for line in (path/'cases.jsonl').read_text().splitlines()]
    lookup={hashlib.sha256(str(tuple(r[k] for k in KEY)).encode()).hexdigest()[:12]:r for r in records}
    frame=pd.DataFrame(records); frame['experiment']=name
    frame['scale_log_error']=np.abs(np.log(frame.scale_processed.where(frame.scale_processed>0)/frame.scale_clean.where(frame.scale_clean>0)))
    frame['zero_scale_summary']=(frame.scale_processed<=0)|(frame.scale_clean<=0)
    allsc.append(frame)
    examples=sorted((path/'examples').glob('*.npz'))
    expected={'main':100,'ablation':300}[name]
    if len(examples)!=expected:
        raise SystemExit(f"{name}: expected {expected} private NPZs in {path/'examples'}, found {len(examples)}. See README; original inputs are not redistributed.")
    for p in examples:
        r=lookup[p.stem]
        with np.load(p) as z:
            h=z['history']; o=z['observed']; X=z['processed']; y=z['target']; paths=z['samples']
        assert np.isclose(crps(y,paths),r['CRPS'],rtol=1e-6,atol=1e-8)
        base={k:r[k] for k in KEY}; base.update(experiment=name,file=str(p.relative_to(ROOT)))
        forecast.append(dict(base,**{k:r[k] for k in ['MASE','CRPS','coverage80','width80','interval_score80']}))
        hs=scale(h); ht=tokens(h,hs); valid=np.isfinite(h)
        # actual simulator corruption status: known only retrospectively, not used for prediction.
        untouched=valid & np.isfinite(o) & (h==o)
        for i,x in enumerate(X):
            s=scale(x); t=tokens(x,s)
            scaled_h=tokens(h,s)
            joint=valid & np.isfinite(x)
            retain=untouched & np.isfinite(x)
            rows.append(dict(base,draw=i,n=len(x),scale_ratio=float(s/hs),abs_log_scale=float(abs(np.log(s/hs))),
                trailing=trailing(x),observed_trailing=trailing(o),clean_trailing=trailing(h),
                missing_frac=np.mean(~np.isfinite(x)),joint_frac=joint.sum()/valid.sum(),
                changed_by_scale=np.mean(scaled_h[valid]!=ht[valid]),
                bins_by_scale=np.mean(np.abs(scaled_h[valid]-ht[valid])),
                actual_bin_shift=np.mean(np.abs(t[joint]-ht[joint])) if joint.any() else np.nan,
                actual_changed=np.mean(t[joint]!=ht[joint]) if joint.any() else np.nan,
                untouched_bin_shift=np.mean(np.abs(t[retain]-ht[retain])) if retain.any() else np.nan,
                saturation=np.mean((t[np.isfinite(x)]==3)|(t[np.isfinite(x)]==4095))
            ))
d=pd.DataFrame(rows); f=pd.DataFrame(forecast); a=pd.concat(allsc)
d.to_csv(OUT/'token_draw_audit.csv',index=False); f.to_csv(OUT/'saved_forecasts.csv',index=False)
# equal-weight each unique saved case, not each context draw; same contexts across ablation models.
g=d.groupby(['experiment','model','dataset','kind','method']).mean(numeric_only=True).reset_index()
g.to_csv(OUT/'token_case_audit.csv',index=False)
a.groupby(['experiment','model','kind','severity','method']).agg(median=('scale_log_error','median'),mean=('scale_log_error','mean'),max=('scale_log_error','max'),count=('scale_log_error','count'),zero_scale_summaries=('zero_scale_summary','sum')).to_csv(OUT/'full_scale_audit.csv')
print('npz',f.groupby('experiment').size().to_dict(),'draws',d.groupby('experiment').size().to_dict())
print('Audit complete; saved file scores verified against recorded case rows.')
