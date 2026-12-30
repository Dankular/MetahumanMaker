"""Direction-dependent lip detail for a linear, additive normal stack.

The renderer must already provide the pose's registered combined normal and
the signed lip overlay used in it. The returned overlay replaces only that
layer. No material parameters are inferred from a scatter or makeup slot.
"""
import math
import numpy as np
from scipy.ndimage import gaussian_filter

if __package__:
    from . import portrait_fields, portrait_skin
else:
    import portrait_fields
    import portrait_skin


def _texture(value, shape, low=None, high=None):
    a = np.asarray(value)
    if (a.shape != shape or a.dtype.kind!='f' or not np.isfinite(a).all() or
            (low is not None and a.min()<low) or (high is not None and a.max()>high)):
        raise ValueError('Different or unregistered surface samples')
    return a


def pose_axis(fields, height, tensor, confidence):
    """Re-estimate the groove axis from the driven surface using the original chart mask."""
    shape = np.shape(height)
    if len(shape)!=2 or min(shape)<3:
        raise ValueError('Expected a registered relief band')
    h = _texture(height,shape)
    strain = _texture(tensor,shape+(3,))
    weight = _texture(confidence,shape,0.,1.)
    lip = _texture(fields['cosmetic'],shape,0.,1.)
    support = _texture(fields['support'],shape,0.,1.)
    driven = h+portrait_skin.directional(h,strain,weight)
    axis = portrait_fields.direction(driven,strain,lip)
    axis[...,2] *= support
    return axis


def native_lipline(fields, normal, previous, *, axis=None, strength=1.):
    """Redistribute high-frequency slopes without replacing the authored lip line.

    The linear RG pair contains the existing normal encoded as .5 + .5*n.
    The chart has increasing Y down and the encoded normal has increasing Y
    up. XYZ in previous are signed contributions to that encoded texture.
    The exponent pair has determinant one before the safety clamp and half
    precision quantization. Strength zero always returns the exact input.
    """
    shape = np.shape(previous)[:2]
    if (len(shape)!=2 or min(shape)<3 or not isinstance(strength,(int,float))
            or not math.isfinite(strength) or not 0.<=strength<=1.):
        raise ValueError('Unsafe directional gain or layout')
    base = _texture(previous,shape+(3,),-1.,1.)
    if not strength:
        return base.copy()
    xy = _texture(normal,shape+(4,),0.,1.)[...,:2].astype(np.float32,copy=False)
    uv = _texture(fields['tangent'] if axis is None else axis,shape+(3,),-1.,1.)
    support = _texture(fields['support'],shape,0.,1.)
    lip = np.maximum(*[_texture(fields[k],shape,0.,1.) for k in ('lip_outer','lip_wet')])
    amount = strength*np.minimum(lip,uv[...,2])
    valid = (amount>.0001)&(support>0.)
    if uv[...,2].min()<0. or uv[...,2].max()>.27 or np.any(
            np.abs(np.linalg.norm(uv[valid,:2],axis=1)-1.)>.001):
        raise ValueError('Unsupported directional field')
    if not valid.any():
        return base.copy()
    # Project onto the two unoriented axes of the local distribution.
    # A sign flip of either axis cancels in the outer product.
    along = uv[...,:2]
    across = along[...,::-1]*np.array([-1.,1.],np.float32)
    code = np.array([1.,-1.],np.float32)
    slopes = (xy-gaussian_filter(xy,(1.15,1.15,0.)))*code
    du = np.expm1(-amount)*(slopes*along).sum(-1)
    dv = np.expm1(amount)*(slopes*across).sum(-1)
    delta = du[...,None]*along+dv[...,None]*across
    delta *= np.minimum(1.,.026/np.maximum(np.linalg.norm(delta,axis=-1),1.e-8))[...,None]
    out = base.copy()
    out[valid,:2] = (base[valid,:2]+delta[valid]*code).astype('f2')
    updated = xy[valid]+(out[valid,:2]-base[valid,:2])
    if updated.min()<0. or updated.max()>1. or np.max(np.abs(out[valid,:2]))>1.:
        raise ValueError('Directional overlay would clip')
    return out


def _quality(q):
    return isinstance(q,(int,float)) and math.isfinite(q)


def decision(reports, *, clean, restored):
    """Distinguish a registered normal field from a visible specular change.

    Require independent dry and wet samples in each pose on both sides.
    A directional shading response with no robust highlight change is useful
    for diagnosis but does not enable an effect on an artist's active head.
    """
    if not isinstance(reports,dict) or not isinstance(clean,bool) or not isinstance(restored,bool):
        raise ValueError('Missing paired exposure controls')
    missing,unresolved = [],[]
    for phase in ('neutral','smile'):
        for zone in ('lip_outer_L','lip_outer_R','lip_wet_L','lip_wet_R'):
            name = phase+'.'+zone
            row = reports.get(phase,{}).get(zone,{})
            strength = row.get('agreement')
            shifted = row.get('shifted')
            if (not _quality(strength) or not _quality(shifted) or
                    abs(strength)>1.000001 or abs(shifted)>1.000001 or
                    strength<=max(.5,shifted+.1) or type(row.get('samples'))!=int or row['samples']<32):
                missing.append(name)
                continue
            visible = set(row.get('visible',[]))
            signed = set(row.get('signed',{}).get('half_vector',[]))
            if 'sweep' not in signed or not {'left','right','home'}.intersection(visible&signed):
                unresolved.append(name)
    ready = bool(restored and clean and not missing and not unresolved)
    return dict(status='review' if ready else 'hold',unregistered=missing,
                unresolved_highlights=unresolved,clean=clean,restored=restored,applied=False)
