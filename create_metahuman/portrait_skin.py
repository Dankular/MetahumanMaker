"""Regional portrait maps in linear space, shared by Blender jobs and local tests.

The reference atlas is 1024 texels wide. Heights are relative texel units.
The pigment channels are optical-density proxies with no physiological units.
"""
import numpy as np
from scipy.ndimage import gaussian_filter as blur, map_coordinates

if __package__:
    from .skin_uv import PORTRAIT_ZONES as REGIONS
else:
    from skin_uv import PORTRAIT_ZONES as REGIONS
# Density, (vertical, horizontal) spread, displacement, roughness shift.
PORES = {
    'nose': (.145, (.64, .62), .031, -.044),
    'cheek': (.082, (.98, .59), .041, .032),
    'forehead': (.105, (.51, 1.18), .022, -.023),
    'lips': (.185, (2.25, .48), .024, -.036),
    'body': (.103, (.94, .76), .014, .012),
    'ears': (.07, (.87, .8), .024, .012),
}
ABSORPTION = np.array([[.49, .18], [.72, .8], [1., .57]], dtype=np.float32)


def split_height(h):
    large=blur(h,2.4)
    mid=blur(h,.77)
    return np.stack([large,mid-large,h-mid],axis=-1)


def variance(slope,sigma=1.6):
    # Second central moment discarded as the sampling footprint grows.
    mu=blur(slope,(sigma,sigma,0))
    return np.maximum(0.,blur(np.square(slope).sum(2),sigma)-np.square(mu).sum(2))


def strain_tensor(rest,driven,tri,uv):
    # Per triangle texture-space principal stretch from the change in first
    # fundamental form. Rotate back into UV to orient the convolution kernel.
    def edges(v):
        a,b,c=v.transpose(1,0,2)
        return np.stack((b-a,c-a),axis=2)
    U=edges(uv)
    valid=np.abs(np.linalg.det(U))>1.e-11
    U[~valid]=np.eye(2)
    inv=np.linalg.inv(U)
    def metric(x):
        J=edges(x[tri])@inv
        return J.transpose(0,2,1)@J
    G=metric(rest);P=metric(driven)
    eig,Q=np.linalg.eigh(G)
    S=(Q*(np.maximum(eig,1.e-6)**-.5)[:,None,:])@Q.transpose(0,2,1)
    Gd=S@P@S
    lam,R=np.linalg.eigh(Gd)
    signed=np.clip(.5*np.log(np.maximum(lam,1.e-8)),-.35,.35)
    T=(R*signed[:,None,:])@R.transpose(0,2,1)
    valid&=eig[:,0]>.0001
    w=np.abs(np.linalg.det(U))*valid
    w=np.minimum(w,np.percentile(w,95))
    A=np.zeros((len(rest),4))
    for idx in tri.T:
        np.add.at(A,idx,np.column_stack([T[:,0,0],T[:,1,1],T[:,0,1],np.ones(len(T))])*w[:,None])
    return A[:,:3]/A[:,3:4].clip(1.e-12)


def support(charts):
    """Two-texel line filter plus one gradient tap must fit inside a chart."""
    from scipy.ndimage import maximum_filter,minimum_filter,distance_transform_edt
    a=np.asarray(charts)
    if a.ndim!=2:raise ValueError('Chart labels must be 2D')
    valid=(a>0)&(minimum_filter(a,7,mode='constant')==maximum_filter(a,7,mode='constant'))
    return np.minimum(distance_transform_edt(valid)/3.,1.).astype('f4')


def directional(height,tensor,confidence=None):
    """Return displacement *delta* in texels. Tensor order is xx, yy, xy.

    Filter along both principal directions of symmetric log stretch. Each
    symmetric 5-tap kernel blurs in extension and sharpens in compression.
    Opposing principal strains retain a shear response at zero trace. As the
    area changes, attenuate the opposing lobe and include isotropic relief
    from the corresponding change in thickness. This is a bounded model,
    not a calibrated measurement of a particular person's elasticity.
    """
    h=np.asarray(height,dtype='f4')
    t=np.asarray(tensor,dtype='f4')
    if h.ndim!=2 or t.shape!=h.shape+(3,) or not np.isfinite(t).all() or not np.isfinite(h).all():
        raise ValueError('Invalid UV tensor or displacement')
    if confidence is None:confidence=support(np.ones(h.shape,'u1'))
    if confidence.shape!=h.shape or not np.all((confidence>=0)&(confidence<=1)):
        raise ValueError('Invalid chart support')
    y,x=np.nonzero((confidence>0)&(np.max(np.abs(t),axis=-1)>1.e-6))
    out=np.zeros_like(h)
    if not len(x):return out
    xx,yy,xy=t[y,x].T
    tr=xx+yy
    radial=np.hypot(xx-yy,2*xy)
    major=.5*(tr+radial)
    minor=.5*(tr-radial)
    angle=.5*np.arctan2(2*xy,xx-yy)
    c,s=np.cos(angle),np.sin(angle)
    base=h[y,x]
    px,py=x.astype('f4'),y.astype('f4')
    def line(u,v):
        # Binomial [1,4,6,4,1]/16 smoothing minus identity.
        response=np.zeros_like(base)
        for r,w in ((1.,.25),(2.,.0625)):
            a=map_coordinates(h,(py+r*v,px+r*u),order=1,mode='nearest')
            b=map_coordinates(h,(py-r*v,px-r*u),order=1,mode='nearest')
            response+=w*((a-base)+(b-base))
        return response
    d0,d1=line(c,s),line(-s,c)
    area=np.tanh(tr*6.)
    mixed=np.clip(-4*major*minor/np.maximum(radial**2,1.e-12),0.,1.)
    def strength(value):
        oppose=np.maximum(-np.sign(value)*area,0.)
        return .39*np.tanh(value*5.)*(1.-.88*oppose)
    delta=strength(major)*d0+strength(minor)*d1+.14*mixed*area*(d0+d1)
    out[y,x]=np.clip(delta,-.07,.07)*confidence[y,x]
    return out


def slopes(rest,posed,trace,region):
    out={}
    for name,signed in [('compression',trace<-.055),('stretch',trace>.055)]:
        use=region & signed
        n=int(use.sum())
        result={'texels':n,'status':'insufficient'}
        if n>=32:
            a=np.sum(rest[use]**2,dtype=float)
            b=np.sum(posed[use]**2,dtype=float)
            if a>1.e-10:
                ratio=float(np.sqrt(b/a))
                trend=ratio>1. if name=='compression' else ratio<1.
                result.update(slope_ratio=round(ratio,5),status='expected direction' if trend else 'recheck')
        out[name]=result
    return out


def pigments(linear):
    """Return two relative pigment fields while keeping sharp albedo detail separate."""
    rgb = np.asarray(linear, np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or not np.isfinite(rgb).all():
        raise ValueError('Expected finite linear RGB skin')
    base = blur(rgb, (1.25, 1.25, 0)).clip(.02, 1.)
    return (-np.log(base) @ np.linalg.pinv(ABSORPTION).T).clip(0, 3)


def _noise(rng, shape, density, sigma):
    pits = (rng.random(shape, dtype=np.float32) < density) * (1 + rng.random(shape, dtype=np.float32))
    field = blur(pits, sigma)
    field = blur(field, 3.) - field
    return np.clip(field / max(float(field.std()), 1e-6), -3., 3.)


def _uv_fields(points, triangles, uv, weights, shape, rest=None):
    """Resolve the actual UV chart for each texel, using the existing photo rasterizer."""
    if __package__:
        from .photo_color_core import raster
    else:
        from photo_color_core import raster
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    uv = np.array(uv, dtype=np.float64, copy=True)
    uv[..., 1] = 1 - uv[..., 1]
    if (triangles.shape != uv.shape[:2] or uv.shape[1:] != (3, 2)
            or not len(uv) or not np.isfinite(uv).all() or not np.isfinite(points).all()
            or points.shape[1:] != (3,) or not np.issubdtype(triangles.dtype, np.integer)
            or triangles.min() < 0 or triangles.max() >= len(points)):
        raise ValueError('Expected matched per-corner UVs and fitted mesh triangles')
    _, corners = np.unique(np.column_stack([triangles.ravel(), uv.reshape(-1, 2)]),
                           axis=0, return_inverse=True)
    corners = corners.reshape(triangles.shape)
    graph = coo_matrix((np.ones(corners.size), (corners.ravel(), np.roll(corners, 1, axis=1).ravel())),
                       shape=(corners.max()+1,)*2)
    _, labels = connected_components(graph, directed=False)
    tensor = None
    if rest is not None:
        if rest.shape != points.shape or not np.isfinite(rest).all():
            raise ValueError('Strain needs a matching rest mesh')
        # Convert the local coordinates to a consistent scale. Do not mix tensors
        # on opposite sides of a UV seam even when they share a position.
        scale = 100. / max(1e-8, float(np.ptp(rest, axis=0).max()))
        positions = np.empty(len(labels), int)
        positions[corners] = triangles
        tensor = strain_tensor(rest[positions]*scale, points[positions]*scale, corners, uv)
    atlas = np.zeros((*shape, len(REGIONS)+3), np.float32)
    charts = np.zeros(shape, np.int32)
    for indices, face, tri in zip(corners, triangles, uv, strict=True):
        hit = raster(tri, shape[1], shape[0])
        if hit is None:
            continue
        y, x, bary = hit
        label = labels[indices[0]] + 1
        previous = charts[y, x]
        charts[y, x] = np.where((previous == 0) | (previous == label), label, -1)
        atlas[y, x, :len(REGIONS)] = bary @ weights[face]
        if tensor is not None:
            atlas[y, x, -3:] = bary @ tensor[indices]
    return atlas[..., :len(REGIONS)].clip(0, 1), atlas[..., -3:], support(charts)


def _rows(field, shape, start, end):
    if field.shape == shape:
        return field[start:end]
    y = (np.arange(start, end, dtype=np.float32)+.5) * field.shape[0]/shape[0] - .5
    x = (np.arange(shape[1], dtype=np.float32)+.5) * field.shape[1]/shape[1] - .5
    return map_coordinates(field, np.broadcast_arrays(y[:, None], x), order=1, mode='nearest')


def settings(values):
    bounds = {'detail': (0., 1.), 'melanin': (-1., 1.), 'haemoglobin': (-1., 1.)}
    if set(values) != set(bounds) | {'strain', 'seed'}:
        raise ValueError('Incomplete portrait skin settings')
    for key, (low, high) in bounds.items():
        value = values[key]
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError('Invalid portrait skin ' + key)
    if type(values['strain']) is not bool or type(values['seed']) is not int or not 0 <= values['seed'] < 2**31:
        raise ValueError('Invalid deformation or pore seed')
    return values


def bake(color, height, geometry, controls, mask, valid, protect=None, strength=1., *, directory=None):
    """Apply one protected height contribution to Maker's retained RNM input."""
    values = settings(controls)
    shape = height.shape
    if (color.shape != shape+(3,) or valid.shape != shape or mask.shape != shape
            or (protect is not None and protect.shape != shape) or not 0 <= strength <= 1):
        raise ValueError('Mismatched portrait material inputs')
    points, faces, uv, weights, rest = geometry
    if (weights.shape != (len(points), len(REGIONS)) or not np.isfinite(weights).all()
            or weights.min() < 0 or weights.max() > 1):
        raise ValueError('Missing fitted portrait weights')
    if values['strain'] and rest is None:
        raise ValueError('Evaluate a posed mesh with matching rest positions for strain')
    ratio = max(1., max(shape)/1024.)
    size = tuple(max(1, round(n / ratio)) for n in shape)
    masks, tensor, interior = _uv_fields(points, faces, uv, weights, size, rest if values['strain'] else None)
    if not interior.any():
        raise ValueError('No unambiguous UV chart interiors')
    regions = dict(zip(REGIONS, np.moveaxis(masks, -1, 0), strict=True))
    rng = np.random.default_rng(values['seed'])
    pores = np.zeros(size, np.float32)
    finish = np.zeros_like(pores)
    coverage = np.zeros_like(pores)
    for name, (density, sigma, intensity, rough) in PORES.items():
        zone = regions[name] * (1 - regions['orbital'])
        if name != 'lips':
            zone *= 1 - regions['lips']
        pores += zone * _noise(rng, size, density, sigma) * intensity
        finish += zone * rough
        coverage += zone
    roots = np.clip(regions['roots'] + .24*regions['cheek'] + .23*regions['forehead'] + .55*regions['body'], 0, 1)
    root_height = .022 * roots * _noise(rng, size, .029, (.75, .65))
    pores += root_height
    coverage = np.maximum(coverage, roots).clip(0, 1)
    if not (coverage * interior).any():
        raise ValueError('No supported regions. Choose an explicit masked region or use native face weights.')
    pores *= interior
    delta = directional(pores, tensor, interior) if values['strain'] else np.zeros_like(pores)
    relief = pores + delta
    trace = np.clip(tensor[..., 0] + tensor[..., 1], -.32, .32)
    slopes_rest = np.stack(np.gradient(pores), axis=-1)
    slopes_new = np.stack(np.gradient(relief), axis=-1)
    lost = variance(slopes_new)
    pit = np.clip(-relief/.08, 0, 1)
    oil = np.clip(relief/.08, 0, 1)
    finish = (finish + pit*.034 - oil*.040 - .073*trace*coverage) * interior
    density = np.array([values['melanin'], values['haemoglobin']], np.float32)
    skin = coverage * interior * (1 - regions['lips']) * (1 - regions['orbital'])
    gate = np.empty(shape, np.float32)
    for y in range(0, shape[0], 128):
        end = min(shape[0], y+128)
        w = mask[y:end] * valid[y:end] * strength
        if protect is not None:
            w *= 1 - protect[y:end]
        gate[y:end] = np.clip(w, 0, 1)
        if density.any():
            a, b = max(0, y-6), min(shape[0], end+6)
            # Sample unmodified neighborhoods even at tile boundaries.
            block = color[a:b].copy()
            if y:
                block[:y-a] = carry
            carry = block[end-a-6:end-a].copy()
            fields = pigments(block)[y-a:end-a]
            shift = (fields * density) @ ABSORPTION.T
            weight = gate[y:end] * _rows(skin, shape, y, end)
            color[y:end] *= np.exp(-.115 * shift * weight[..., None])
            np.clip(color[y:end], 0, 1, out=color[y:end])
        gate[y:end] *= values['detail']
        height[y:end] += ratio * _rows(relief, shape, y, end) * gate[y:end]
    report = dict(settings=values, raster_size=list(size[::-1]), physiological_recovery=False,
                  region_texels={name:int(np.count_nonzero((v > .05) & (interior > 0)))
                                 for name,v in regions.items()},
                  strain_checks={key:slopes(slopes_rest, slopes_new, trace, value*interior > .25)
                                 for key,value in regions.items() if values['strain'] and value.any()})
    if directory is not None:
        if __package__:
            from .portrait_fields import bake as bake_fields
        else:
            from portrait_fields import bake as bake_fields
        report['fields'] = bake_fields(directory, geometry, regions, tensor, interior, pores, relief,
                                       gate, finish, root_height=root_height*interior)
    return (gate, finish, lost, pit), report


def finish_maps(roughness, cavity, fields):
    """Couple roughness, oil and cavity to the same relief and normal footprint."""
    gate, finish, lost, pit = fields
    for target, layer, multiplier in ((roughness, finish, 1.), (cavity, pit, .045)):
        for y in range(0, len(target), 128):
            end = min(len(target), y+128)
            shape = target.shape
            w = _rows(gate, shape, y, end)
            block = target[y:end]
            change = _rows(layer, shape, y, end) * multiplier
            if target is roughness:
                spread = _rows(lost, shape, y, end)
                baseline = block.clip(.25, .9)
                change += (baseline**4 + spread*.5)**.25 - baseline
            block[:] = np.clip(block + w*change, 0, 1)
