"""Run paired corruption robustness experiments on original Chronos checkpoints."""
import argparse, csv, hashlib, json, time
from pathlib import Path
import numpy as np
from robust_methods import corrupt, contexts, metrics
BENCH={'exchange_rate':30,'monash_weather':30,'ercot':24,'monash_nn5_weekly':8,'monash_tourism_monthly':24}
SCENARIOS=[('clean',0.),('outlier',.01),('outlier',.05),('noise',.25),('noise',1.),('missing',.1),('missing',.3),('block',.1),('block',.3)]
METHODS=['raw','linear','impute','smooth']

def seed(*x): return int.from_bytes(hashlib.sha256(':'.join(map(str,x)).encode()).digest()[:4],'little')

def load_cases(ds,h,limit,toy=False):
    if toy:
        for i in range(min(limit or 8,8)):
            r=np.random.default_rng(seed('toy',ds,i)); t=np.arange(160+h); x=10+np.sin(t*2*np.pi/12)+.01*t+r.normal(0,.2,len(t)); yield str(i),x[:-h],x[-h:],12
        return
    from datasets import load_dataset
    import pandas as pd
    from gluonts.time_feature import get_seasonality
    data=load_dataset('autogluon/chronos_datasets',ds,split='train'); cases=[]
    for j,row in enumerate(data):
        ts=pd.DatetimeIndex(row['timestamp']); freq=pd.infer_freq(ts)
        if freq is None: continue
        m=get_seasonality(freq)
        for key,v in row.items():
            if key=='timestamp' or not isinstance(v,(list,np.ndarray)): continue
            try: x=np.asarray(v,dtype=float)
            except (ValueError,TypeError): continue
            if x.ndim==1 and len(x)==len(ts) and len(x)>h+max(10,m) and np.isfinite(x[-h:]).all() and np.isfinite(x[:-h]).any(): cases.append((f'{j}:{key}',x[:-h],x[-h:],m))
    if limit and len(cases)>limit:
        cases=[cases[i] for i in sorted(np.random.default_rng(42).choice(len(cases),size=limit,replace=False))]
    yield from cases

def predict(pipe, ctx, h, samples, rng_seed, batch):
    n=len(ctx); per=samples//n
    assert samples%n==0 and per>=1
    if pipe is None: # smoke-only non-Chronos surrogate; never scientific evidence
        rng=np.random.default_rng(rng_seed); result=[]
        for x in ctx:
            a=x[np.isfinite(x)]; result.append(a[-1]+rng.normal(0,max(np.std(a),.01),(per,h)))
        return np.concatenate(result)
    import torch
    torch.manual_seed(rng_seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(rng_seed)
    results=[]
    for start in range(0,n,batch):
        t=torch.tensor(ctx[start:start+batch],dtype=torch.float32)
        s=pipe.predict(t,prediction_length=h,num_samples=per).detach().float().cpu().numpy()
        results.append(s.reshape(-1,h))
    return np.concatenate(results)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',default='.'); p.add_argument('--out',required=True); p.add_argument('--models',nargs='+',default=['public']); p.add_argument('--datasets',nargs='+',choices=BENCH,default=list(BENCH)); p.add_argument('--methods',nargs='+',choices=METHODS,default=METHODS); p.add_argument('--limit',type=int,default=12); p.add_argument('--samples',type=int,default=40); p.add_argument('--contexts',type=int,default=4); p.add_argument('--batch',type=int,default=2); p.add_argument('--repeats',type=int,default=1); p.add_argument('--context-length',type=int,default=512); p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto'); p.add_argument('--pilot',action='store_true'); p.add_argument('--toy',action='store_true'); a=p.parse_args()
    if a.contexts<2 or a.samples%a.contexts or a.samples<20 or a.repeats<1 or a.limit<0 or a.batch<1 or a.context_length<8: p.error('samples >=20 and divisible by contexts >=2; positive repeats/batch')
    cfg=vars(a).copy(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True); manifest=out/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=cfg: raise RuntimeError('Existing output has different settings; use a new --out')
    manifest.write_text(json.dumps(cfg,indent=2)); f=out/'cases.jsonl'; completed=set()
    if f.exists():
        for line in f.read_text().splitlines():
            row=json.loads(line); completed.add(tuple(row[k] for k in ['model','dataset','id','kind','severity','repeat','method']))
    scenarios=[('clean',0.),('outlier',.05),('noise',1.),('missing',.3),('block',.3)] if a.pilot else SCENARIOS
    cases={ds:list(load_cases(ds,BENCH[ds],a.limit,a.toy)) for ds in a.datasets}
    if not all(cases.values()): raise RuntimeError('No eligible cases for a dataset')
    for model in (['TOY_NOT_CHRONOS'] if a.toy else a.models):
        pipe=None
        if not a.toy:
            import torch
            from chronos import ChronosPipeline
            device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
            path='amazon/chronos-t5-mini' if model=='public' else str(Path(a.root)/'runs'/model/'model') if model in ['mixed','real','synthetic'] else model
            dtype=torch.float32 if device=='cpu' else (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32)
            print('Loading',path,device,dtype,flush=True); pipe=ChronosPipeline.from_pretrained(path,device_map=device,torch_dtype=dtype)
        for ds,cs in cases.items():
            h=BENCH[ds]; begin=time.monotonic(); count=0
            for ident,hist,y,m in cs:
                # Use the exact same truncated context and seasonal denominator for every scenario/method.
                hist=np.asarray(hist[-a.context_length:],float); hist[~np.isfinite(hist)]=np.nan
                if not np.isfinite(hist).any(): continue
                for kind,severity in scenarios:
                    for rep in range(1 if kind=='clean' else a.repeats):
                        obs,truth=corrupt(hist,kind,severity,np.random.default_rng(seed(ds,ident,kind,severity,rep)))
                        # No method gets truth or the simulated contamination rate.
                        for method in a.methods:
                            key=(model,ds,ident,kind,severity,rep,method)
                            if key in completed: continue
                            tic=time.monotonic(); x=contexts(obs,m,method,a.contexts,np.random.default_rng(seed(ds,ident,kind,severity,rep,method)))
                            s=predict(pipe,x,h,a.samples,seed(model,ds,ident,rep),a.batch)
                            if s.shape!=(a.samples,h) or not np.isfinite(s).all(): raise ValueError(f'Invalid samples: {key}')
                            row=dict(zip(['model','dataset','id','kind','severity','repeat','method'],key)); row.update(metrics(hist,y,s,m)); row.update(seconds=time.monotonic()-tic,original_observed=int(np.isfinite(hist).sum()),corrupted_count=int(truth.sum()),input_observed=float(np.isfinite(x).sum(axis=1).mean()),scale_clean=float(np.nanmean(np.abs(hist))),scale_corrupt=float(np.nanmean(np.abs(obs))),scale_processed=float(np.nanmean(np.nanmean(np.abs(x),axis=1))))
                            with f.open('a') as w: w.write(json.dumps(row,allow_nan=False)+'\n')
                            completed.add(key); count+=1
                            if ident==cs[0][0] and rep==0 and (kind=='clean' or severity==max(v for k,v in scenarios if k==kind)):
                                ex=out/'examples'; ex.mkdir(exist_ok=True)
                                tag=hashlib.sha256(str(key).encode()).hexdigest()[:12]
                                np.savez_compressed(ex/f'{tag}.npz',history=hist,observed=obs,processed=x,target=y,samples=s,model=model,dataset=ds,kind=kind,severity=severity,method=method)
                print(f'{model} {ds} {ident}: completed ({count} new rows; {time.monotonic()-begin:.1f}s)',flush=True)
        del pipe
        if not a.toy:
            if torch.cuda.is_available(): torch.cuda.empty_cache()
    print('Finished:',f,flush=True)
if __name__=='__main__': main()
