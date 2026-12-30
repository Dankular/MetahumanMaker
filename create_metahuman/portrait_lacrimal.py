"""Cross-register the head's medial orbital mask with the real capture.

A co-located macro camera gives independent material evidence.  Its screen
extent says nothing about the donor's physical anatomy.  Widths below are
measured colour transitions as fractions of the observed aperture.
"""
import numpy as np
from scipy.ndimage import map_coordinates

if __package__:
    from . import portrait_corner as corner
else:
    import portrait_corner as corner


def _basis(camera):
    a,d = np.asarray(camera['ahead']),np.asarray(camera['down'])
    basis = np.stack((np.cross(a,d),d,a)).astype(float)
    if (basis.shape!=(3,3) or not np.allclose(basis@basis.T,np.eye(3),atol=2.e-5)
            or not np.allclose(basis[0],camera.get('right',basis[0]),atol=2.e-5)
            or not np.isfinite(camera['focal']) or camera['focal']<=0.):
        raise ValueError('Different camera basis')
    return basis


def _project(xy, camera, size, lens, raster):
    """Transfer registered pixel centres through the common optical origin."""
    source = np.asarray(camera['at'],float)
    if (source.shape!=(3,) or not np.isfinite(source).all()
            or not np.array_equal(source,lens['at']) or not len(xy)):
        raise ValueError('Require a co-located macro witness')
    h,w = raster.shape
    p = np.column_stack((xy-size/2.,np.full(len(xy),camera['focal']*size/1024.)))
    rays = p@_basis(camera)@_basis(lens).T
    if np.min(rays[:,2])<=0.:
        raise ValueError('Eye behind the observer')
    ip = rays[:,:2]*(lens['focal']*w/1024.)/rays[:,2:]+[w/2.-.5,h/2.-.5]
    inside = ((ip>=0)&(ip<=[w-1.,h-1.])).all(1)
    sample = map_coordinates(raster,ip[inside,::-1].T,order=1,mode='constant')
    return dict(observed=int(inside.sum()),projected=int(len(ip)),mask_pixels=int((sample>.5).sum()),
                fraction=float(np.mean(sample)) if inside.all() else None)


def measure(rgb, record, *, inner, camera, lens, mip):
    """Project onto precisely the same original pixels used for the colour test."""
    mask = np.asarray(mip,dtype=float)
    if (mask.ndim!=2 or len(mask)!=mask.shape[1] or not np.isfinite(mask).all()
            or not 0.<=mask.min()<=mask.max()<=1. or rgb.shape[0]!=rgb.shape[1]
            or record['sensor_scale']!=1.):
        raise ValueError('Require a linear native mask and uncropped square sensor')
    reading = corner.measure(rgb,record,inner=inner)
    if reading['status']!='measured':
        return reading
    center,basis,radius,bounds = corner.reflections._aperture(record)
    start,end = bounds[0][0,[0,-1]]
    lo = np.floor(center-5.*radius).astype(int).clip(0,len(rgb))
    hi = np.ceil(center+5.*radius).astype(int).clip(0,len(rgb))
    y,x = np.mgrid[lo[1]:hi[1],lo[0]:hi[0]]
    coords = np.stack((x,y),axis=2)+.5
    u,v = np.moveaxis((coords-center)@basis.T/radius,-1,0)
    top,low = (np.interp(u,*curve) for curve in bounds)
    at = (u-start)/(end-start)
    if inner=='right':
        at = 1.-at
    inside = (v-top)/np.maximum(.05,low-top)
    gate = (inside>.2)&(inside<.8)&(low-top>.05)&(np.hypot(u,v)>1.05)
    for row in reading['bands']:
        left,right = row['span']
        xy = coords[gate&(at>=left)&(at<right)]
        if len(xy)!=row['samples']:
            raise ValueError('Different registration of the orbital band')
        if len(xy):
            row['native_region'] = _project(xy,camera,len(rgb),lens,mask)
    return reading


def _span(rows):
    """Interpolate a single half-contrast crossing. Never extrapolate."""
    if len(rows)<3 or not all(v.get('status')=='measured' for v in rows):
        return None
    x = np.array([sum(v['span'])/2. for v in rows])
    y = np.array([v['redness'] for v in rows])
    if not np.isfinite(y).all() or y[0]-y[-1]<=.05 or np.any(np.diff(x)<=0):
        return None
    level = (y[0]+y[-1])*.5
    hits = np.flatnonzero((y[:-1]>=level)&(y[1:]<level))
    if len(hits)!=1:
        return None
    i = hits.item()
    return float(x[i]+(x[i+1]-x[i])*(level-y[i])/(y[i+1]-y[i]))


def residual(reference, repeats):
    """Require the same sign against both native repeats for each measured band."""
    if len(repeats)!=2 or any(q['inner']!=reference['inner'] for q in repeats):
        raise ValueError('Expected paired repeats of the same medial corner')
    out = dict(status='insufficient',bands=[],width=None)
    if any(len(q['bands'])!=len(corner._BANDS) for q in [reference,*repeats]):
        return out
    for i,span in enumerate(corner._BANDS):
        base,a,b = [q['bands'][i] for q in [reference,*repeats]]
        if any(list(span)!=v['span'] for v in (base,a,b)):
            raise ValueError('Different medial region')
        row = dict(span=list(span),samples=[v['samples'] for v in (base,a,b)],status='insufficient')
        out['bands'].append(row)
        if any(v['status']!='measured' for v in (base,a,b)):
            continue
        row.update(status='measured',head=[v.get('native_region',{}).get('fraction') for v in (a,b)])
        out['status'] = 'measured'
        for key in ('brightness','redness'):
            old,first,last = [v[key] for v in (base,a,b)]
            if not np.isfinite([old,first,last]).all():
                raise ValueError('Invalid colour samples')
            low,high = sorted([first-old,last-old])
            row[key] = dict(source=float(old),signed=[float(low),float(high)],
                sign='positive' if low>high-low else 'negative' if high<low-high else 'unresolved')
    values = [_span(q['bands']) for q in [reference,*repeats]]
    if None not in values:
        out['width'] = dict(source=values[0],native=values[1:],
                            signed=[v-values[0] for v in values[1:]])
    return out
