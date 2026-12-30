"""Evaluate clothed studio shots using independent, photographed limb-to-neck ratios."""
import math


def _check(test, reason):
    if not test:
        raise ValueError(reason)


def _linear(rgb):
    _check(len(rgb)==3 and all(math.isfinite(x) and 0<x<255 for x in rgb),'Clipped skin sample')
    return [v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4 for v in (x/255 for x in rgb)]


def zones(frame, skin, points, *, radius=10):
    """Sample a disk only when segmentation, dynamic range and local shading allow."""
    import numpy as np
    rgb=np.asarray(frame)
    mask=np.asarray(skin)
    _check(rgb.dtype==np.uint8 and rgb.shape==mask.shape+(3,) and mask.ndim==2 and
           np.isfinite(mask).all() and 4<=radius<=32,'Wrong skin mask, colour data or gate')
    samples={}
    dy,dx=np.ogrid[-radius:radius+1,-radius:radius+1]
    disk=dx**2+dy**2<=radius**2
    for key,point in points.items():
        x,y=np.rint(point).astype(int)
        if x<radius or y<radius or x+radius>=mask.shape[1] or y+radius>=mask.shape[0]:
            continue
        rect=np.s_[y-radius:y+radius+1,x-radius:x+radius+1]
        pixels=rgb[rect]
        keep=disk & (mask[rect]>.82) & (pixels.min(axis=2)>13) & (pixels.max(axis=2)<247)
        if keep.sum()<.75*disk.sum():
            continue
        values=pixels[keep].astype(float)
        luma=values@[.2126,.7152,.0722]
        if np.ptp(np.percentile(luma,[10,90]))>35:
            continue
        lo,hi=np.percentile(luma,[50.5,63.5])
        samples[key]=dict(rgb=np.median(values[(luma>=lo)&(luma<=hi)],axis=0).tolist(),
                          pixels=int(keep.sum()))
    return samples


def observations(samples, targets):
    """Preserve each reference, including disagreements. Only pair photographed stations."""
    _check('neck' in samples and len(targets)>=2,'Require a neck and independent views')
    neck=_linear(samples['neck']['rgb'])
    results={}
    for reference,zones in targets.items():
        _check(zones and isinstance(reference,str),'Missing reference')
        for region,ratio in zones.items():
            _check(len(ratio)==3 and all(math.isfinite(v) and v>0 for v in ratio),
                   'Nonphysical limb-to-neck ratio')
            slot=reference+'/'+region
            if region not in samples:
                results[slot]=None
                continue
            observed=_linear(samples[region]['rgb'])
            target=[v*n for v,n in zip(ratio,neck)]
            results[slot]=[math.log(t/x) for t,x in zip(target,observed)] if max(target)<1 else None
    return results


def assess(original, trial, release, *, max_head_delta, clipping):
    """Require every photographed region to improve beyond repeat and release variation."""
    _check(min(len(group) for group in (original,trial,release))>=2,'Two independent frames per phase')
    _check(all(set(r)==set(original[0]) for group in (original,trial,release) for r in group),
           'Inconsistent target stations')
    _check(original[0] and math.isfinite(max_head_delta) and math.isfinite(clipping) and
           0<=clipping<=1 and max_head_delta>=0, 'Invalid paired observations')
    tests={}
    for label in original[0]:
        rows=[r[label] for r in (*original,*trial,*release)]
        if any(v is None for v in rows):
            tests[label]=dict(passed=False,reason='No stable paired sample')
            continue
        _check(all(len(v)==3 and all(math.isfinite(x) for x in v) for v in rows),
               'Nonfinite colour difference')
        controls=[r[label] for r in (*original,*release)]
        varied=[r[label] for r in trial]
        before=[min(abs(v[k]) for v in controls) for k in range(3)]
        after=[max(abs(v[k]) for v in varied) for k in range(3)]
        noise=[max(max(v[k] for v in rows)-min(v[k] for v in rows) for rows in (controls,varied))
               for k in range(3)]
        gain=[a-b for a,b in zip(before,after)]
        tests[label]=dict(before=before,after=after,repeat=noise,gain=gain,
                          passed=all(g>n for g,n in zip(gain,noise)))
    return dict(paired=tests,head_change=max_head_delta,hand_clipping=clipping,
                eligible=all(v['passed'] for v in tests.values()) and max_head_delta<=2. and clipping<=.01)



def protect_head(original, trial, release):
    """Check face changes beyond repeat noise, including a separate release control."""
    import numpy as np
    a,b,c=(np.asarray(x) for x in (original,trial,release))
    _check(a.shape==b.shape==c.shape and a.ndim==3 and a.shape[2]==3 and
           a.shape[0]>=2 and a.shape[1]>=16 and all(x.dtype==np.uint8 for x in (a,b,c)),
           'Use equally sampled head pairs from an unchanged skin mask')
    a,b,c=(x.astype(np.int16) for x in (a,b,c))
    def compare(first,second):
        gap=np.maximum(0,np.maximum(first.min(0)-second.max(0),second.min(0)-first.max(0)))
        uncertainty=np.maximum(2,np.maximum(np.ptp(first,axis=0),np.ptp(second,axis=0)))
        return dict(p95=float(np.percentile(gap,95)),p99=float(np.percentile(gap,99)),stable=float((gap>uncertainty).mean()),
                    bias=[float(x) for x in np.median((second.mean(0)-first.mean(0)),axis=0)])
    release=compare(a,c)
    original=compare(a,b)
    returned=compare(c,b)
    joint=compare(np.concatenate([a,c]),b)
    # A two-versus-two comparison has a wider tail than four controls versus two
    # candidates. Compare equal-count tails against the release, and retain the
    # absolute two-code limit at the 95th percentile of each independent pair.
    delta=max(joint['p99'],*(v['p95'] for v in (original,returned,release)),
              *(abs(x) for v in (original,returned,release,joint) for x in v['bias']))
    # Equal-sized pairs measure the false alarm rate independently of the joint score.
    clear=(max(original['stable'],returned['stable'])<=release['stable']+.001 and
           max(original['p99'],returned['p99'])<=max(2.,release['p99']))
    return dict(control=release,first=original,second=returned,joint=joint,delta=delta,clear=bool(clear))
