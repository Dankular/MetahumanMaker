"""Residual iris relief on top of a native corneal refraction shader.

Work in millimetres and the texture's +U, +V, outward frame. The native
shader already maps a ray onto the nominal iris plane. Only the difference
between that plane and the measured/synthetic height is applied here.
"""
import numpy as np
from scipy.ndimage import map_coordinates
if __package__:
    from . import portrait_optics as optics
else:
    import portrait_optics as optics


def _through(xy, height, direction, index):
    """Local slope of the ray inside the cornea at the existing plane hit.

    Intersect the internal ray with the spherical interface and enforce
    Snell's law there by reciprocity. Return no offset for a ray beyond
    the visible cap. This does not project the iris texture a second time.
    """
    d = optics._unit(np.asarray(direction, dtype=float))
    if d.shape!=(3,) or not np.isfinite(d).all() or d[2]<=.05:
        raise ValueError('Require a source in front of this eye')
    p = np.empty(xy.shape[:-1]+(3,), dtype=float)
    p[..., :2] = xy
    p[..., 2] = optics.CORNEA-optics.DEPTH+height
    slack = optics.CORNEA**2-np.sum(p*p,axis=-1)
    ray = d
    for _ in range(9):
        axial = np.sum(p*ray,axis=-1)
        length = np.sqrt(np.maximum(0.,axial**2+slack))-axial
        normal = (p+length[...,None]*ray)/optics.CORNEA
        cosine = np.sum(normal*d,axis=-1)
        transmitted = np.sqrt(np.maximum(0.,1.-(1.-cosine**2)/index**2))
        prev, ray = ray, d/index+(transmitted-cosine/index)[...,None]*normal
    valid = (slack>0.) & (cosine>0.) & (ray[...,2]>.1) & (np.linalg.norm(prev-ray,axis=2)<.0002)
    slope = ray[...,:2]/np.maximum(.1,ray[...,2:3])
    return np.where(valid[...,None],slope,0.),np.where(valid,ray[...,2],0.)


def _sample(field, coords):
    if field.dtype==np.float16:
        field = field.astype('f4')
    return map_coordinates(field,np.moveaxis(coords[...,::-1],2,0),order=1,mode='nearest')


def solve(height, camera, lights, *, ior=optics.INDEX):
    """Trace signed height along the eye ray and test visibility of each light tap.

    lights is a sequence of (local direction, irradiance weight) pairs.
    No specular source, pigment or photographic highlight is used to infer
    height. Invalid or unsupported light samples add no occlusion.
    """
    h = np.asarray(height,dtype=float)
    if (h.ndim!=2 or h.shape[0]!=h.shape[1] or not 48<=len(h)<=512 or
            not np.isfinite(h).all() or np.abs(h).max()>.15 or not 1.30<=ior<=1.50):
        raise ValueError('Require a bounded square iris relief in mm and a supported ocular index')
    n = len(h)
    pitch = 2.*optics.IRIS/n
    axis = np.arange(n,dtype=float)
    grid = np.stack(np.meshgrid(axis,axis),axis=-1)
    xy = (grid+.5-n*.5)*pitch
    active = np.sum(xy**2,axis=-1)<optics.IRIS**2
    h = np.where(active,h,0.)
    slope,seen = _through(xy,0.,camera,ior)
    span = float(np.abs(h).max())
    # Search toward the interior to keep the nearest intersection even if
    # an oblique ray meets more than one fibre. Refine the first bracket.
    dz = np.full_like(h,span)
    found = np.zeros_like(active)
    step = span/8.
    if span>0.:
        for z in np.linspace(span,-span,17):
            crossed = _sample(h,grid+slope*(z/pitch))>=z
            dz = np.where(crossed & ~found,z,dz)
            found |= crossed
        for _ in range(8):
            step *= .5
            z = dz+step
            dz = np.where(_sample(h,grid+slope*(z/pitch)[...,None])>=z,z,dz)
    visible = active & (seen>0.)
    offset = np.where(visible[...,None],slope*dz[...,None],0.)
    total = np.zeros_like(h)
    blocked = np.zeros_like(h)
    taps = list(lights)
    if not 1<=len(taps)<=25:
        raise ValueError('Require one to 25 registered key samples')
    for direction,weight in taps:
        if not np.isfinite(weight) or weight<=0.:
            raise ValueError('Invalid incident weight')
        tangent,cosine = _through(xy,h,direction,ior)
        shade = np.zeros_like(active)
        if span>0.:
            for z in np.linspace(0.,2.*span,25)[1:]:
                other = _sample(h,grid+tangent*(z/pitch))
                shade |= other>h+z+.0001
        total += weight*cosine
        blocked += weight*cosine*shade
    if not np.any(total[visible]>0.):
        raise ValueError('No valid illuminated iris')
    occlusion = np.where(visible,blocked/np.maximum(total,1.e-12),0.)
    # Shadow is a property of the material point, so advect it by the same
    # relief offset when sampling the authored shadow mask.
    return dict(offset_mm=offset.astype('f4'),occlusion=occlusion.astype('f4'),
                visible=visible,coverage=(total>0.)&visible)


def sample(pattern, encoded_normal, fields, *, displacement=True, shadow=True):
    """Remap native Details, Shadow and Secondary channels plus the inner normal.

    The packed pupil in alpha is never moved. Preserve the outer normal and
    all original channel values outside the affected annulus.
    """
    color = np.asarray(pattern)
    normal = np.asarray(encoded_normal)
    shift = np.asarray(fields['offset_mm'])
    loss = np.asarray(fields['occlusion'])
    if (color.ndim!=3 or color.shape[-1]!=4 or color.shape[0]!=color.shape[1]
            or normal.shape not in (color.shape,color.shape[:2]+(3,))
            or not 48<=color.shape[0]<=2048 or shift.shape!=loss.shape+(2,)
            or loss.ndim!=2 or loss.shape[0]!=loss.shape[1]
            or not all(np.isfinite(v).all() for v in (color,normal,shift,loss))
            or loss.min()<0. or loss.max()>1. or np.abs(shift).max()>.4
            or color.dtype.kind!='f' or normal.dtype.kind!='f'):
        raise ValueError('Invalid linear iris atlas or optical fields')
    n = len(color)
    axis = np.arange(n,dtype=np.float32)
    pixels = np.stack(np.meshgrid(axis,axis),axis=-1)
    lookup = (pixels+.5)*(len(loss)/n)-.5
    if displacement:
        offset = np.stack([_sample(shift[...,i],lookup) for i in range(2)],axis=-1)
        pixels += offset*(n/(2.*optics.IRIS))
        lookup += offset*(len(loss)/(2.*optics.IRIS))
    target,detail = color.copy(),normal.copy()
    if displacement:
        for i in range(3):
            target[...,i] = _sample(color[...,i],pixels)
            detail[...,i] = _sample(normal[...,i],pixels)
    if shadow:
        target[...,1] *= 1.-_sample(loss,lookup)
    return target,detail


def register(points, uv, center):
    """Recover the local +U, +V and pole directions from a posed globe in cm.

    Compute the frame independently on each eye. A mirrored atlas is valid.
    """
    xyz = np.asarray(points,dtype=float)
    eye = np.asarray(center,dtype=float)
    q = np.asarray(uv,dtype=float)-.5
    if (xyz.ndim!=2 or xyz.shape[1]!=3 or q.shape!=(len(xyz),2) or eye.shape!=(3,) or
            len(xyz)<20 or not all(np.isfinite(a).all() for a in (xyz,q,eye))):
        raise ValueError('Need corresponding globe positions and texture coordinates')
    r = np.linalg.norm(q,axis=1)
    use = (r>.02)&(r<.18)
    pole = xyz[r.argmin()]
    if r.min()>.01 or use.sum()<16 or not .6<np.linalg.norm(pole-eye)<1.9:
        raise ValueError('Missing registered iris pole or inconsistent globe scale')
    axis = optics._unit(pole-eye)
    local = xyz[use]-pole
    local -= np.outer(local@axis,axis)
    tangent = np.linalg.lstsq(q[use],local,rcond=None)[0]
    u,s,v = np.linalg.svd(tangent,full_matrices=False)
    basis = np.vstack((u@v,axis))
    if (s[1]<.5 or s[0]/s[1]>1.35 or
            not np.allclose(basis@basis.T,np.eye(3),atol=1.e-6)):
        raise ValueError('Degenerate or skewed eye UV frame')
    return basis


def rectangle(eye, basis, position, focus, width, height):
    """Nine equal-area taps of a world-space, zero-roll soft key."""
    origin,source,aim = [np.asarray(v,dtype=float) for v in (eye,position,focus)]
    frame = np.asarray(basis,dtype=float)
    if (not all(v.shape==(3,) and np.isfinite(v).all() for v in (origin,source,aim))
            or frame.shape!=(3,3) or not np.allclose(frame@frame.T,np.eye(3),atol=1.e-6)
            or not 0.<width<1.e4 or not 0.<height<1.e4):
        raise ValueError('Invalid emitter or eye frame')
    axis = optics._unit(aim-source)
    along = np.cross([0.,0.,1.],axis)
    if np.linalg.norm(along)<1.e-5:
        raise ValueError('Need a registered nonvertical rectangular source')
    right = optics._unit(along)
    up = np.cross(axis,right)
    lights = []
    for i in (-1,0,1):
        for j in (-1,0,1):
            p = source+right*(i*width/3.)+up*(j*height/3.)-origin
            direction = optics._unit(p)
            local = frame@direction
            if local[2]>.05 and direction@axis<0.:
                lights.append((local.tolist(),float(-(direction@axis)/(p@p))))
    if not lights:
        raise ValueError('Emitter behind the visible cornea')
    return lights
