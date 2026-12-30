"""Measure the nasal eye margin and corneal highlights on a registered aperture."""
import numpy as np

if __package__:
    from . import portrait_reflections as reflections
else:
    import portrait_reflections as reflections


_BANDS = ((.02,.08),(.08,.14),(.14,.20),(.20,.26))


def measure(rgb, record, *, inner, shift=(0.,0.)):
    """Keep neighbouring regions independent, at original sensor resolution.

    Set inner to the nasal end of the registered aperture, 'left' or 'right'
    in **image** coordinates. This is intentionally independent of material
    handedness and does not infer a caruncle mesh from painted eye makeup.
    """
    if inner not in ('left','right'):
        raise ValueError('Specify the nasal end in image coordinates')
    source = reflections.measure(rgb,record,shift=shift)
    result = dict(status='insufficient',inner=inner,reflection=source,bands=[])
    white = source.get('bands',{}).get('sclera',{})
    if 'rgb' not in white or source.get('sensor_radius',0)<14. or white['level']<18.:
        return result
    center,basis,radius,bounds = reflections._aperture(record)
    scale = float(record['sensor_scale'])
    c = (center-np.asarray(shift,float))/scale
    r = radius/scale
    sclera = np.asarray(white['rgb'])
    if min(sclera)<9.:
        return result
    # Crop only the sampling grid. No interpolation or warping of observations.
    lo = np.floor(c-5.*r).astype(int).clip(0)
    hi = np.ceil(c+5.*r).astype(int).clip(0)
    data = rgb[lo[1]:hi[1],lo[0]:hi[0]].astype(float)
    y,x = np.indices(data.shape[:2])
    xy = (np.stack((x+lo[0]+.5,y+lo[1]+.5),axis=-1)-c)/r
    u,v = np.moveaxis(xy@basis.T,-1,0)
    top,low = (np.interp(u,*curve) for curve in bounds)
    vertical = (v-top)/np.maximum(.05,low-top)
    start,end = bounds[0][0,[0,-1]]
    position = (u-start)/(end-start)
    if inner=='right':
        position = 1.-position
    visible = ((vertical>.2)&(vertical<.8)&(low-top>.05)&(np.hypot(u,v)>1.05))
    for left,right in _BANDS:
        valid = visible&(position>=left)&(position<right)
        values = data[valid]
        row = dict(span=[left,right],samples=int(valid.sum()),status='insufficient')
        result['bands'].append(row)
        if len(values)<16 or len(np.unique(y[valid]))<3 or len(np.unique(x[valid]))<3:
            continue
        color = np.median(values,axis=0)
        if min(color)<9. or max(color)>246.:
            row['status'] = 'clipped'
            continue
        level = float(color@reflections._Y)
        red = (color[0]/color[1:].mean())/(sclera[0]/sclera[1:].mean())
        row.update(status='measured',level=level,brightness=level/white['level'],redness=float(red))
    if any(row['status']=='measured' for row in result['bands']):
        result['status'] = 'measured'
    return result


def response(reference, control, test, release):
    """Require two independent repeats and a return in each supported band."""
    if min(map(len,(control,test,release)))<2:
        raise ValueError('Two frames per state are required')
    if any(row['inner']!=reference['inner'] for group in (control,test,release) for row in group):
        raise ValueError('Mismatched nasal end')
    raw = lambda group:[row['reflection'] for row in group]
    optical = reflections.response(reference['reflection'],raw(control),raw(test),raw(release))
    bands = []
    for i,span in enumerate(_BANDS):
        row = dict(span=list(span),status='insufficient')
        bands.append(row)
        samples = [reference,*control,*test,*release]
        if any(len(q['bands'])<=i or q['bands'][i]['status']!='measured' for q in samples):
            continue
        if any(q['bands'][i]['span']!=list(span) for q in samples):
            raise ValueError('Different medial windows')
        row.update(status='measured',samples=[q['bands'][i]['samples'] for q in samples])
        for key,floor in [('brightness',.01),('redness',.015),('level',1.)]:
            target = reference['bands'][i][key]
            old = np.array([q['bands'][i][key] for q in (*control,*release)])
            new = np.array([q['bands'][i][key] for q in test])
            if not np.isfinite(np.r_[target,old,new]).all():
                raise ValueError('Invalid observed eye colour')
            noise = max(floor,float(np.ptp(old)),float(np.ptp(new)))
            before,after = np.abs(old-target),np.abs(new-target)
            status = ('closer' if before.min()-after.max()>noise else
                      'further' if after.min()-before.max()>noise else 'hold')
            row[key] = dict(status=status,target=float(target),noise=noise,
                            base=[float(old.min()),float(old.max())],trial=[float(new.min()),float(new.max())])
    return dict(bands=bands,optical=optical)
