"""Paired key-light subtraction with propagated linear-half precision.

Capture the same material twice under the native key and twice with only
the key's specular gain set to zero. Repeat for the candidate and a return.
Subtracting the key-off term removes changes in the diffuse slope. Rounding
uncertainty propagates from *four source colours*, not from the much smaller
subtracted result.
"""
import numpy as np


def _read(pair):
    a = np.asarray(pair,float)
    if a.ndim!=3 or a.shape[0]!=2 or a.shape[2]!=3 or not np.isfinite(a).all() or abs(a).max(initial=0.)>65504.:
        raise ValueError('Require two matched RGB half exposures')
    weights = np.array([.2126,.7152,.0722])
    ulp = np.exp2(np.maximum(-24,np.frexp(np.abs(a))[1]-11))
    return a@weights,.5*(ulp@weights)


def _key(source):
    if len(source)!=2:
        raise ValueError('Supply key on and key off pairs')
    (a,ea),(b,eb) = map(_read,source)
    if a.shape!=b.shape:
        raise ValueError('Mismatched sensor cells')
    # Evaluate every on/off pairing. Adjacent exposures can be correlated.
    return tuple((x[:,None]-y[None,:] if i==0 else x[:,None]+y[None,:]).reshape(4,x.shape[1])
                 for i,(x,y) in enumerate(((a,b),(ea,eb))))


def difference(original, trial, returned, xy, *, predictor=None):
    """Report a repeatable response, physical signature and omitted cells.

    A key-dependent difference may exist without moving as predicted. Keep
    these results separate. Never treat a successful signed fit as proof of
    an anisotropic BRDF.
    """
    a,b,c = map(_key,(original,trial,returned))
    p = np.asarray(xy)
    n = a[0].shape[1]
    if (b[0].shape!=a[0].shape or c[0].shape!=a[0].shape
            or p.shape!=(n,2) or not np.issubdtype(p.dtype,np.integer) or (p<0).any()
            or len(np.unique(p,axis=0))!=n):
        raise ValueError('Require matched, unique registered integer pixels')
    if predictor is not None:
        predictor = np.asarray(predictor,float)
        if predictor.shape!=(n,) or not np.isfinite(predictor).all():
            raise ValueError('Invalid fixed lighting predictor')
    base = np.concatenate((a[0],c[0]))
    err = np.concatenate((a[1],c[1]))
    changed = b[0]
    # Minimum guaranteed change after independent rounding in all four
    # input terms, including a return to the original material.
    up = (changed-b[1]).min(0)-(base+err).max(0)
    down = (base-err).min(0)-(changed+b[1]).max(0)
    deviation = np.maximum(np.ptp(base,axis=0),np.ptp(changed,axis=0))
    resolved = np.maximum(up,down)>deviation
    floor = b[1].max(0)+err.max(0)
    tile = p//8
    groups = []
    for fold in (0,1):
        ids = tile.sum(1)%2==fold
        count = int(ids.sum())
        _,labels = np.unique(tile[ids],axis=0,return_inverse=True)
        tiles = int(labels.max(initial=-1))+1
        changed_tiles = len(np.unique(labels.ravel()[resolved[ids]]))
        row = dict(samples=count,tiles=tiles,resolved_tiles=changed_tiles,
                   brighter=int((ids&(up>deviation)).sum()),darker=int((ids&(down>deviation)).sum()),
                   response='insufficient',direction='insufficient')
        groups.append(row)
        if count<12 or tiles<2:
            continue
        lo = min(np.linalg.norm(x[ids]-y[ids]) for x in base for y in changed)
        uncertainty = np.linalg.norm(np.maximum(deviation,floor)[ids])
        row.update(min_rms=float(lo/count**.5),uncertainty_rms=float(uncertainty/count**.5))
        row['response'] = ('detected' if changed_tiles>=2 and int(resolved[ids].sum())>=4
                           and lo>uncertainty else 'unresolved')
        if predictor is None or count<48 or tiles<6:
            continue
        h = predictor[ids]-predictor[ids].mean()
        norm = h@h
        if norm<1.e-16:
            continue
        values = (changed[:,None,ids]-base[None,:,ids]).reshape(-1,count)
        delta = values-values.mean(1,keepdims=True)
        gain = delta@h/norm
        rounding = float(floor[ids]@abs(h)/norm)
        repeat = float(max(np.ptp(base[:,ids]@h),np.ptp(changed[:,ids]@h))/norm)
        scatter = np.linalg.norm(np.bincount(labels.ravel(),weights=h*(delta.mean(0)-gain.mean()*h)))
        se = float(scatter*np.sqrt(tiles/(tiles-1.))/norm)
        bound = max(3.*se,2.*repeat,rounding)
        sign = 'positive' if gain.min()>bound else 'negative' if gain.max()<-bound else 'unresolved'
        row.update(direction=sign,repeat=repeat,cluster_se=se,rounding=rounding,
                   lower=float(gain.min()-bound),upper=float(gain.max()+bound))
    def both(key):
        outcomes = {r[key] for r in groups}
        return ('insufficient' if 'insufficient' in outcomes else
                next(iter(outcomes)) if len(outcomes)==1 else 'inconsistent')
    return dict(response=both('response'),direction=both('direction'),resolved=int(resolved.sum()),
                samples=n,partitions=groups)
