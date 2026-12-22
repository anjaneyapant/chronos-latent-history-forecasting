"""Inference-only latent-context sampling.
All routines take historical context only; no true corruption labels are used.
"""
import numpy as np


def mad(x):
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    return float(1.4826*np.median(np.abs(x-np.median(x)))) if len(x) else 0.


def reference(x):
    x=np.asarray(x,float); a=x[np.isfinite(x)]
    if not len(a): raise ValueError('empty observed context')
    return max(mad(np.diff(a))/np.sqrt(2), mad(a)*.05, np.max(np.abs(a))*1e-7, 1e-8)


def corrupt(x, kind, severity, rng):
    x=np.asarray(x,float); y=x.copy(); valid=np.flatnonzero(np.isfinite(x)); mask=np.zeros(len(x),bool)
    scale=max(mad(x),reference(x))
    if kind=='clean': return y,mask
    if kind=='outlier':
        # Vary frequency; fixed amplitude multiplier (signed normal errors).
        mask[valid]=rng.random(len(valid))<severity
        y[mask]+=rng.normal(0,8*scale,mask.sum())
    elif kind=='noise':
        mask[valid]=True; y[valid]+=rng.normal(0,severity*scale,len(valid))
    elif kind=='missing':
        mask[valid]=rng.random(len(valid))<severity; y[mask]=np.nan
    elif kind=='block':
        n=min(len(x)-1,max(1,round(severity*len(x)))); start=rng.integers(0,len(x)-n+1)
        mask[start:start+n]=np.isfinite(x[start:start+n]); y[mask]=np.nan
    else: raise ValueError(kind)
    if not np.isfinite(y).any(): raise ValueError('corruption removed all observations')
    return y,mask


def seasonal_offsets(x,m):
    """Robust seasonal offsets after local median detrending; no future values."""
    x=np.asarray(x,float); n=len(x)
    if m<=1 or n<3*m or m>n//3: return np.zeros(n)
    trend=np.array([np.nanmedian(x[max(0,i-m//2):min(n,i+m//2+1)]) if np.isfinite(x[max(0,i-m//2):min(n,i+m//2+1)]).any() else np.nan for i in range(n)])
    r=x-trend; offset=np.zeros(m)
    for j in range(m):
        a=r[j::m]; offset[j]=np.nanmedian(a) if np.isfinite(a).any() else 0
    offset-=np.median(offset)
    return offset[np.arange(n)%m]


def latent_paths(x,m,k,rng,denoise=False):
    """Approximate Bayesian local-level smoother with robust plug-in variances.
    A fixed historical seasonal offset is removed then restored. Forward filtering
    backward sampling draws temporally correlated latent histories. For imputation,
    only missing positions change; denoise=True also samples observed latent values.
    """
    x=np.asarray(x,float); n=len(x); off=seasonal_offsets(x,m); z=x-off
    finite=np.isfinite(z); a=z[finite]; unit=reference(z)
    # Robust local scale; heuristic Q/R split, not identified from one window.
    q=max(.5*unit**2,1e-16); r=max(.5*unit**2,1e-16)
    means=np.empty(n); var=np.empty(n); mu=float(a[0]); v=max(mad(a)**2,10*q)
    for t in range(n):
        v+=q
        if finite[t]:
            gain=v/(v+r); mu+=gain*(z[t]-mu); v*=1-gain
        means[t]=mu; var[t]=v
    paths=np.empty((k,n))
    paths[:,-1]=rng.normal(means[-1],np.sqrt(var[-1]),k)
    for t in range(n-2,-1,-1):
        j=var[t]/(var[t]+q)
        paths[:,t]=rng.normal(means[t]+j*(paths[:,t+1]-means[t]),np.sqrt(max(var[t]*(1-j),0.)))
    paths+=off
    if not denoise: paths[:,finite]=x[finite]
    return paths


def contexts(x,m,method,k,rng):
    x=np.asarray(x,float)
    if method=='raw': return x[None,:]
    if method=='impute': return latent_paths(x,m,k,rng)
    if method=='smooth': return latent_paths(x,m,k,rng,denoise=True)
    if method=='linear':
        valid=np.flatnonzero(np.isfinite(x)); return np.interp(np.arange(len(x)),valid,x[valid])[None,:]
    raise ValueError(method)


def metrics(clean,y,s,m):
    y=np.asarray(y); s=np.asarray(s); q=np.quantile(s,np.arange(1,10)/10,axis=0); e=y-q[4]
    d=np.abs(clean[m:]-clean[:-m]); d=d[np.isfinite(d)]; d=float(d.mean()) if len(d) else 0
    u=y[None,:]-q; qs=np.arange(1,10)[:,None]/10
    lo,hi=q[0],q[-1]; width=hi-lo
    crps=np.mean(np.abs(s-y),axis=0)-np.mean((2*np.arange(1,len(s)+1)-len(s)-1)[:,None]*np.sort(s,axis=0),axis=0)/len(s)
    return dict(MASE=float(np.mean(np.abs(e))/d) if d>0 else None,MAE=float(np.mean(np.abs(e))),pinball=float(2*np.maximum(qs*u,(qs-1)*u).mean(axis=0).sum()),absolute_target=float(np.abs(y).sum()),coverage80=float(((y>=lo)&(y<=hi)).mean()),width80=float(width.mean()),interval_score80=float((width+10*np.maximum(lo-y,0)+10*np.maximum(y-hi,0)).mean()),CRPS=float(crps.mean()))
