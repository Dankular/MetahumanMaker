"""Pack fitted visibility, anisotropy and scatter distance without baking light into pigment.

Blender expects mesh and scatter distances in the same world units. The
geometric upper bound is distinct from a measured transmission calibration.
"""
import numpy as np


def _read(fields, key, shape=None, bounds=None):
    value = np.asarray(fields[key],np.float32)
    if ((shape is not None and value.shape!=shape) or value.ndim not in (2,3) or
            min(value.shape[:2])<2 or not np.isfinite(value).all() or
            (bounds and (value.min()<bounds[0] or value.max()>bounds[1]))):
        raise ValueError('Invalid portrait transport field '+key)
    return value


def _normalize(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-8)


def native(fields, stock):
    """Reorient the signed tangent-space residual over sampled linear RGBA.

    Both Y axes point down. Preserve the authored normal length, alpha and
    unused coordinates. Access is a conservative envelope of the two sources,
    never a second multiplication of existing occlusion.
    """
    base = _read({'stock':stock},'stock',bounds=(0.,1.))
    if base.ndim!=3 or base.shape[2]!=4:
        raise ValueError('Expected sampled bent normal RGB and visibility alpha')
    shape = base.shape[:2]
    support = _read(fields,'support',shape,(0.,1.))
    detail = _read(fields,'bent',shape+(3,),(-1.,1.))
    access = _read(fields,'access',shape,(0.,1.))
    residual = np.linalg.norm(detail,axis=-1)
    if np.any((support>0)&((detail[...,2]<0)|(abs(residual-1.)>.005))):
        raise ValueError('Expected unit outward residuals on the registered skin')
    prior = 2.*base[...,:3]-1.
    length = np.linalg.norm(prior,axis=-1,keepdims=True)
    mask = ((length[...,0]>.25)&(prior[...,2]>0)) * support
    n = _normalize(prior)
    # RNM quaternion shortcut. Only the residual (not the atlas itself)
    # changes direction. Neutral detail is bitwise identical to the input.
    t = n.copy()
    t[...,2] += 1.
    u = detail.copy()
    u[...,:2] *= -1.
    combined = t*np.sum(t*u,axis=2,keepdims=True)/np.maximum(t[...,2:],1.e-7)-u
    merged = _normalize(n+(combined-n)*mask[...,None])
    result = base.copy()
    valid = (mask>0)&(merged[...,2]>0)&(np.sum(detail[...,:2]**2,axis=2)>1.e-14)
    result[...,:3] = np.where(valid[...,None],np.clip(.5+.5*merged*length,0.,1.),base[...,:3])
    result[...,3] -= mask*np.maximum(base[...,3]-access,0.)
    return result


def principled(fields, scale, radius):
    """Return double-angle RG, lobe strength B and relative SSS scale A.

    A chord to an opposing wall only bounds the available material. Limit
    the longest existing scatter radius to half that chord or half the
    local curvature radius, whichever is shorter. Keep unknown thickness
    and protected UVs at unity. Never enable scattering or change its hue.
    """
    radius = np.asarray(radius,float)
    if (radius.shape!=(3,) or not np.isfinite(radius).all() or np.min(radius)<0. or
            not np.isfinite(scale) or scale<0):
        raise ValueError('Invalid Principled scattering distances')
    support = _read(fields,'support',bounds=(0.,1.))
    if support.ndim!=2:
        raise ValueError('Expected a scalar UV mask')
    shape = support.shape
    axis = _read(fields,'tangent',shape+(3,),(-1.,1.))
    shell = _read(fields,'thickness',shape)
    curvature = np.abs(_read(fields,'curvature',shape))
    confidence = _read(fields,'confidence',shape,(0.,1.))
    if shell.min()<0 or axis[...,2].min()<0:
        raise ValueError('Negative chord or lobe magnitude')
    tex = np.empty(shape+(4,),np.float32)
    # Storing a double angle makes the two signs of a tangent equivalent.
    # Texture Y grows down. Blender V increases up.
    x,y = np.moveaxis(_normalize(axis[...,:2]),-1,0)
    tex[...,0] = .5+.5*(x*x-y*y)
    tex[...,1] = .5-x*y
    tex[...,2] = np.where(x*x+y*y>.99,np.minimum(axis[...,2],support),0.)
    tex[...,3] = 1.
    depth = float(scale*radius.max())
    if depth>0.:
        trusted = (shell>0)&(confidence>=.6)&(support>0.)
        cap = .5*np.minimum(shell,1./np.maximum(curvature,1.e-12))
        tex[...,3] -= np.where(trusted,support*(1.-np.minimum(cap/depth,1.)),0.)
    return tex.clip(0.,1.)
