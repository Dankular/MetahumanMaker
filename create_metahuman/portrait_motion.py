"""Signed motion tests for registered skin and follicle normal fields.

The renderer and displacement filter may use different tangent conventions.
Compare derivatives only after converting both fields to the UV image frame.
Measurements remain independent by anatomical region, action, pose and camera.
"""
import numpy as np

if __package__:
    from . import portrait_fields_strain as strain
else:
    import portrait_fields_strain as strain


def slopes(decoded):
    """Convert decoded (-dh/du, +dh/dv) normal perturbations into height slopes.

    Both UV components here are image derivatives (positive right/down).
    Inputs are signed pairs after unpacking, without any bias or half scale.
    """
    a = np.asarray(decoded,np.float32)
    if a.ndim!=3 or a.shape[-1]!=2 or not np.isfinite(a).all():
        raise ValueError('Expected finite signed XY tangent fields')
    return a*np.array([-1.,1.],np.float32)


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x,dtype=float))))


def _fit(source,target):
    x,y = source.ravel().astype(float),target.ravel().astype(float)
    base = x@x
    amount = y@y
    if min(base,amount)<1.e-16:
        return dict(status='unresolved')
    ratio = float((x@y)/base)
    return dict(status='measured',gain=ratio,
                signed_agreement=float((x@y)/np.sqrt(base*amount)),
                source_rms=_rms(x),target_rms=_rms(y),residual_rms=_rms(y-x),
                adjusted_rms=_rms(y-ratio*x))


def _axes(tensor,mask):
    if tensor.shape!=mask.shape+(3,) or not np.isfinite(tensor).all():
        raise ValueError('Invalid principal strain tensor')
    x,y,s = np.moveaxis(tensor,-1,0)
    gap = np.hypot(x-y,2*s)
    phi = .5*np.arctan2(2*s,x-y)
    c,d = np.cos(phi),np.sin(phi)
    # At equal eigenvalues there is no preferred direction.
    use = mask&(gap>1.e-5)
    yield 'stretch',use&(.5*(x+y+gap)>.055),c,d
    yield 'compression',use&(.5*(x+y-gap)<-.055),-d,c


def _ratios(name,mask,axis,rest,fields):
    u,v = (q[mask] for q in axis)
    def project(val):
        return val[...,0][mask]*u+val[...,1][mask]*v
    s = project(rest)
    if len(s)<32 or np.linalg.norm(s)<1e-8:
        return dict(samples=len(s),status='insufficient')
    ratios = {k:float(np.linalg.norm(s+project(value))/np.linalg.norm(s)) for k,value in fields.items()}
    sign = -1 if name=='stretch' else 1
    return dict(samples=len(s),status='measured',ratios=ratios,
                expected={k:bool(sign*(ratio-1.)>1.e-6) for k,ratio in ratios.items()})


def fixture(rest,applied,desired,tensor,mask):
    """Compare the active interpolation to a fresh direct evaluation, without baking."""
    if (mask.dtype!=np.bool_ or any(q.shape!=mask.shape+(2,) or not np.isfinite(q).all()
                                      for q in (rest,applied,desired))):
        raise ValueError('Mismatched derivative fields')
    result = {}
    for name,use,u,v in _axes(tensor,mask):
        row = result[name] = _ratios(name,use,(u,v),rest,dict(applied=applied,direct=desired))
        if row['status']=='measured':
            direction = np.stack((u[use],v[use]),axis=-1)
            row['amount'] = _fit((applied[use]*direction).sum(-1),(desired[use]*direction).sum(-1))
    return result


def review(rest,applied,desired,tensor,mask,readings):
    """Check release, repeated motion, one-texel slides and separate principal responses.

    'desired' is the current mesh prediction. 'applied' is the signed
    expression basis sent to the material. Distinguish interpolation
    error from the transfer of that basis to the measured normal buffer.
    """
    out = dict(registration=strain.registration(applied,readings,mask),principal={})
    for name,use,u,v in _axes(tensor,mask):
        row = out['principal'][name] = dict(registration=strain.registration(applied,readings,use))
        if 'valid' in readings:
            use &= readings['valid']
        fields = dict(applied=applied,direct=desired,observed=readings['change'],repeat=readings['repeat'])
        row.update(_ratios(name,use,(u,v),rest,fields))
        if row['status']!='measured':
            continue
        axis = np.stack((u[use],v[use]),axis=-1)
        p = {k:(a[use]*axis).sum(-1) for k,a in fields.items()}
        row['mesh_fit'] = _fit(p['applied'],p['direct'])
        row['transfer'] = _fit(p['applied'],p['observed'])
        delta = abs(row['ratios']['observed']-1.)
        jitter = abs(row['ratios']['observed']-row['ratios']['repeat'])
        row['supported'] = bool(row['registration']['status']=='registered'
            and all(row['expected'].values()) and delta>max(3.*jitter,1.e-6))
        row['status'] = 'supported' if row['supported'] else 'hold'
    return out


def paired(primary,other):
    """Bound a possible amplitude correction only if two angles independently support it.

    Transfer loss due to rendering is not a request for stronger displacement.
    The correction addresses only the signed discrepancy against the child
    evaluation. A global scalar must never hide an opposing direction.
    """
    checks = {}
    for direction in ('stretch','compression'):
        a,b = (q['principal'][direction] for q in (primary,other))
        row = checks[direction] = dict(status='hold')
        if not (a.get('supported') and b.get('supported')):
            continue
        fits = [r['mesh_fit'] for r in (a,b)]
        if any(f.get('signed_agreement',0.)<.85 for f in fits):
            row.update(status='review_basis')
            continue
        gains = [f['gain'] for f in fits]
        row['gains'] = gains
        if max(abs(x-1.) for x in gains)<.04:
            row.update(status='matched')
            continue
        if ((gains[0]-1.)*(gains[1]-1.)<=0 or abs(gains[0]-gains[1])>.10
                or any(f['adjusted_rms']>=.96*f['residual_rms'] for f in fits)):
            row.update(status='view_disagreement')
            continue
        gain = float(np.clip(min(gains,key=lambda n:abs(n-1.)),.90,1.10))
        # A scale learned on one view must help on the other as well.
        improvement = []
        for fit in fits:
            residual = np.hypot(fit['adjusted_rms'],(gain-fit['gain'])*fit['source_rms'])
            improvement.append(float(1.-residual/max(1.e-10,fit['residual_rms'])))
        if min(improvement)<.04:
            continue
        row.update(status='under' if gain>1. else 'over',candidate_gain=gain,
                   predicted_reduction=improvement,applied=False)
    return checks
