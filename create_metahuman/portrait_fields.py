"""Regional skin auxiliaries for the protected material worker.

Texture X increases right and Y increases down. Thickness uses world units.
All vectors are signed. The basis is tangent space unless stated otherwise.
These maps are local estimates, never a calibration of optical coefficients.
"""
from pathlib import Path
import tempfile

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, label

if __package__:
    from . import portrait_skin as skin
    from .photo_color_core import raster
else:
    import portrait_skin as skin
    from photo_color_core import raster


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def _smooth(value, low, high):
    t = np.clip((value-low)/(high-low), 0., 1.)
    return t*t*(3.-2.*t)


def visibility(height, supported):
    """Integrate diffuse visibility and its first moment over eight horizons.

    A sample stops at the first protected texel or cut. A wrapped or adjacent
    chart cannot cast shadows into this one. Return sine of elevation.
    """
    h = np.asarray(height, np.float32)
    if h.ndim != 2 or h.shape != supported.shape or not np.isfinite(h).all():
        raise ValueError('Expected finite height and matching chart support')
    sky = np.zeros(h.shape+(8,), np.float32)
    moment = np.zeros(h.shape+(3,), np.float32)
    access = np.zeros_like(h)
    for k, (dx, dy) in enumerate(((1, 0), (1, 1), (0, 1), (-1, 1),
                                  (-1, 0), (-1, -1), (0, -1), (1, -1))):
        slope = np.zeros_like(h)
        valid = supported > 0
        length = float(np.hypot(dx, dy))
        for step in (1, 2, 3, 4):
            sx, sy = step*dx, step*dy
            valid &= np.roll(supported, (-sy, -sx), axis=(0, 1)) > 0
            if sx:
                valid[:, slice(-sx,None) if sx > 0 else slice(0,-sx)] = False
            if sy:
                valid[slice(-sy,None) if sy > 0 else slice(0,-sy)] = False
            rise = np.roll(h, (-sy, -sx), axis=(0, 1))-h
            np.maximum(slope, rise/(step*length), where=valid, out=slope)
        edge = sky[..., k] = slope/np.sqrt(1.+slope*slope)
        free = 1.-edge*edge
        access += free/8
        radial = free*np.sqrt(free)
        moment[..., 0] += radial*(dx/length)
        moment[..., 1] += radial*(dy/length)
        moment[..., 2] += 1.-edge**3
    moment[moment[..., 2] < 1e-8] = (0, 0, 1)
    return _unit(moment), access, sky


def direct_visibility(horizon, direction, radius=.025):
    """Key visibility only. The diffuse access channel is intentionally absent."""
    light = np.asarray(direction, float)
    if (light.shape != (3,) or not np.isfinite(light).all() or np.linalg.norm(light) < 1e-8
            or horizon.shape[-1] != 8 or not .0001 <= radius <= .5):
        raise ValueError('Invalid incident direction, penumbra or horizon')
    x, y, z = _unit(light)
    if z <= 0:
        return np.zeros(horizon.shape[:-1], np.float32)
    u = np.arctan2(y, x)*4/np.pi % 8.
    i = int(u)
    edge = horizon[..., i % 8]*(1.+i-u)+horizon[..., (i+1) % 8]*(u-i)
    # A perfectly flat unoccluded patch receives the full visible light.
    return _smooth(z-edge, -radius, radius) / _smooth(z, -radius, radius)


def shape_vertices(points, faces):
    """Signed normal variation and consensus opposite-wall exits per vertex.

    Normalize coordinates for the intersection query to make the tolerance
    independent of world units. Missing Embree support leaves all exits unknown.
    """
    p = np.asarray(points, np.float64)
    tri = np.asarray(faces)
    if (p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all()
            or tri.ndim != 2 or tri.shape[1] != 3 or not tri.size
            or not np.issubdtype(tri.dtype, np.integer) or tri.min() < 0 or tri.max() >= len(p)):
        raise ValueError('Invalid surface topology')
    scale = np.ptp(p, axis=0).max()
    if scale < 1e-10:
        raise ValueError('Collapsed surface')
    xyz = (p-p.mean(0))/scale
    a, b, c = np.moveaxis(xyz[tri], 1, 0)
    area = np.cross(b-a, c-a)
    normals = np.zeros_like(xyz)
    for column in tri.T:
        np.add.at(normals, column, area)
    normals = _unit(normals)
    edges = np.stack((tri, np.roll(tri, -1, axis=1)), axis=2).reshape(-1, 2)
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    i, j = edges.T
    dv = xyz[j]-xyz[i]
    ds = (dv*dv).sum(1)
    ok = ds > 1e-14
    slope = ((normals[j]-normals[i])*dv).sum(1)[ok]/ds[ok]
    ends = edges[ok].ravel()
    total = np.bincount(ends, np.repeat(slope, 2), minlength=len(p))
    curvature = total/np.bincount(ends, minlength=len(p)).clip(1)/scale
    result = np.zeros((len(p), 3), np.float32)
    result[:, 0] = curvature
    try:
        from igl.embree import EmbreeIntersector
    except ImportError:
        return result, 'unavailable'
    ray = EmbreeIntersector()
    ray.init(np.asfortranarray(xyz, np.float32), np.asfortranarray(tri, np.int32))
    face_n = _unit(area)
    origin = np.ascontiguousarray(xyz, np.float32)
    tangent = _unit(np.cross(normals, np.eye(3)[np.argmin(np.abs(normals), axis=1)]))
    bitangent = np.cross(normals, tangent)
    distances = np.full((len(p), 5), np.nan)
    active = np.flatnonzero(np.linalg.norm(normals, axis=1) > .99)
    for column, (x, y) in enumerate(((0., 0.), (.18, 0.), (-.18, 0.), (0., .18), (0., -.18))):
        directions = np.ascontiguousarray(_unit(tangent*x+bitangent*y-normals), dtype=np.float32)
        for k in active:
            tid, t, _, _ = ray.intersectRay_first(origin[k], directions[k], .000025, 2.)
            if tid >= 0 and directions[k] @ face_n[tid] > .35:
                distances[k, column] = t*scale/np.sqrt(1+x*x+y*y)
    # A single grazing hit cannot establish thickness, even if it is close.
    have = np.isfinite(distances).sum(1) >= 3
    median = np.nanmedian(distances[have], axis=1)
    agree = np.abs(distances[have]-median[:, None]) <= np.maximum(.25*median[:, None], scale*.0002)
    result[have, 2] = agree.mean(1)
    result[have, 1] = np.where(result[have, 2] >= .6, median, 0.)
    return result, 'opposing_shell_chord'


def shape_atlas(geometry, weights):
    points, faces, uv, _, _ = geometry
    values, method = shape_vertices(points, faces)
    atlas = np.zeros(weights.shape+(3,), np.float32)
    tex = np.asarray(uv, float).copy()
    tex[..., 1] = 1.-tex[..., 1]
    if tex.shape != faces.shape+(2,) or not np.isfinite(tex).all():
        raise ValueError('Missing per-corner shape UVs')
    for f, corners in zip(faces, tex, strict=True):
        hit = raster(corners, weights.shape[1], weights.shape[0])
        if hit is None:
            continue
        y, x, bary = hit
        atlas[y, x] = bary @ values[f]
    atlas[weights <= 0] = 0.
    atlas[..., 1][atlas[..., 2] < .6] = 0.
    return atlas, method


def lip_layers(lips, height, contact=None):
    """Build complementary zones. A supplied wet line takes precedence over a medial estimate."""
    lips = np.clip(np.asarray(lips, np.float32), 0., 1.)
    if lips.shape != height.shape or not np.isfinite(lips).all():
        raise ValueError('Invalid lip mask')
    edge = _smooth(lips, .04, .85).astype(np.float32)
    if contact is None:
        inside = lips > .42
        # A uniformly selected patch has no observed border to locate the wet line.
        if inside.any() and not inside.all():
            distance = distance_transform_edt(inside).astype(np.float32)
            labels, count = label(inside)
            peaks = np.zeros(count+1, np.float32)
            np.maximum.at(peaks, labels, distance)
            contact = _smooth(distance/np.maximum(peaks[labels], 2.), .55, .97)
        else:
            contact = np.zeros_like(edge)
    if contact.shape != lips.shape or not np.isfinite(contact).all():
        raise ValueError('Invalid vermilion contact field')
    wet = edge*_smooth(contact, .28, .83)
    outer = edge*(1.-_smooth(contact, .02, .25))
    gy, gx = np.gradient(height)
    crease = _unit(np.stack((-gx*edge, -gy*edge, np.ones_like(edge)), axis=-1))
    return dict(lip_wet=wet, lip_outer=outer, lip_crease=crease,
                lip_scatter=edge*(1.-.30*contact), cosmetic=edge)


def direction(height, tensor, lip):
    """Find groove tangents and principal extension axes, fading ambiguous orientation."""
    gy, gx = np.gradient(height)
    xx, yy, xy = (gaussian_filter(q, 1.15) for q in (gx*gx, gy*gy, gx*gy))
    coherence = np.hypot(xx-yy, 2*xy)/np.maximum(xx+yy, 1e-12)
    groove = .5*np.arctan2(2*xy, xx-yy)+np.pi/2
    a, b, c = np.moveaxis(tensor, -1, 0)
    gap = np.hypot(a-b, 2*c)
    stretch = .5*(a+b+gap)
    angle = np.where(lip > .5, groove, .5*np.arctan2(2*c, a-b))
    amount = np.where(lip > .5, .26*lip*coherence.clip(0, 1)*_smooth(xx+yy, 1e-7, 1e-5),
                      .25*_smooth(stretch, .005, .085)*_smooth(gap, .01, .095))
    return np.stack((np.cos(angle), np.sin(angle), amount), axis=-1)


def directional_lobe(field, light, roughness=.42):
    """Normal-incidence anisotropic GGX distribution with invariant width product."""
    x, y, strength = np.moveaxis(field, -1, 0)
    l = _unit(np.asarray(light, float))
    if l.shape != (3,) or not np.isfinite(l).all() or not .04 <= roughness <= 1:
        raise ValueError('Invalid key or lobe')
    if l[2] <= 0:
        return np.zeros_like(strength)
    u, v, w = _unit(l+[0., 0., 1.])
    ax = roughness**2*np.exp(-strength)
    ay = roughness**2*np.exp(strength)
    d = ((u*x+v*y)/ax)**2 + ((v*x-u*y)/ay)**2 + w*w
    return 1./(np.pi*ax*ay*d*d)


def _summary(masks, sky, access, directional, shape):
    # Evaluate each region individually at normal and opposite grazing incidence.
    valid = {name: m > .25 for name, m in masks.items()}
    terms = {name: dict(texels=int(v.sum()), keys={}) for name, v in valid.items()}
    for name, v in valid.items():
        terms[name]['reliable_chords'] = int(np.sum(v & (shape[..., 2] >= .6)))
    iso = directional.copy()
    iso[..., 2] = 0.
    for name, key in [('left', (-1., 0., .08)), ('front', (0., 0., 1.)), ('right', (1., 0., .08))]:
        direct = direct_visibility(sky, key)
        change = directional_lobe(directional, key)-directional_lobe(iso, key)
        for region, selected in valid.items():
            if not selected.any():
                continue
            terms[region]['keys'][name] = dict(direct_visibility=float(direct[selected].mean()),
                diffuse_visibility=float(access[selected].mean()),
                double_ao_loss=float((direct[selected]*(1.-access[selected])).mean()),
                lobe_rms=float(np.sqrt((change[selected]**2).mean())))
    return terms


def transport(shape, masks, measures):
    """Fit local responses relative to a uniform scatter control under each key.

    All three buffers must be registered linear luminance. Use independent
    withheld texels, never the fit error, to distinguish a shape effect from
    a global exposure change. Coefficients describe the sampled renderer.
    """
    report = {}
    for light, frames in measures.items():
        if light not in ('front','back'):
            raise ValueError('Expected separately registered front and back light')
        uniform, repeat, test = [np.asarray(frames[k],float) for k in ('uniform','repeat','test')]
        held = np.asarray(frames['heldout'])
        if (held.dtype != np.bool_ or held.shape != shape.shape[:2]
                or any(v.shape != held.shape or not np.isfinite(v).all() for v in (uniform,repeat,test))):
            raise ValueError('Expected linear buffers and a boolean validation set')
        for region, weights in masks.items():
            good = (weights > .25) & (uniform > 1e-6) & (shape[...,2] >= .6)
            train, check = good & ~held, good & held
            row = report.setdefault(region,{})[light] = dict(fit=int(train.sum()),
                withheld=int(check.sum()),status='insufficient')
            if min(train.sum(),check.sum()) < 32:
                continue
            features = shape[train,:2].astype(float)
            centre = features.mean(0)
            spread = features.std(0)
            if np.min(spread) <= 1e-10:
                row['status']='degenerate'
                continue
            matrix = np.column_stack((np.ones(len(features)),(features-centre)/spread))
            if np.linalg.cond(matrix) > 100.:
                row['status']='degenerate'
                continue
            weights_fit = np.linalg.lstsq(matrix,test[train]/uniform[train]-1.,rcond=None)[0]
            coef = weights_fit[1:]/spread
            observed = test[check]-uniform[check]
            baseline = uniform[check]*weights_fit[0]
            expected = baseline+uniform[check]*((shape[check,:2]-centre) @ coef)
            def rms(v):
                return float(np.sqrt(np.mean(v*v)))
            residual = rms(observed-expected)
            noise = rms(uniform[check]-repeat[check])
            gain = rms(observed-baseline)-residual
            row.update(status='resolved' if gain > max(3*noise, 1e-6) else 'hold',
                       curvature=float(coef[0]), shell=float(coef[1]), intercept=float(weights_fit[0]-centre@coef),
                       residual=residual, improvement=gain, noise=noise)
    return report


def bake(directory, geometry, regions, tensor, interior, pores, relief, gate, finish, *,
         root_height=None, contact=None, measurements=None, scatter=None):
    """Extend an existing protected bake. Never re-fit the subject or regenerate its pore seed."""
    if (pores.ndim != 2 or min(pores.shape) < 3 or tensor.shape != pores.shape+(3,)
            or any(v.shape != pores.shape for v in (interior, relief, finish, *regions.values()))
            or any(not np.isfinite(v).all() for v in (pores, relief, tensor, gate, interior, finish))
            or gate.ndim != 2):
        raise ValueError('Invalid atlas or protected portrait input')
    w = skin._rows(gate, pores.shape, 0, len(pores)).clip(0, 1)
    support = w*interior
    masks = {k:v*support for k, v in regions.items()}
    if not all(np.isfinite(v).all() for v in masks.values()):
        raise ValueError('Invalid regional weights')
    bent, access, horizon = visibility(relief, support)
    shape, method = shape_atlas(geometry, support)
    lips = lip_layers(regions['lips']*interior, relief, contact)
    axis = direction(relief, tensor, lips['cosmetic'])
    axis[..., 2] *= support
    maps = dict(bent=bent, access=access, horizon=horizon, curvature=shape[..., 0],
                thickness=shape[..., 1], confidence=shape[..., 2], tangent=axis, support=support)
    for key, layer in lips.items():
        if key == 'lip_crease':
            maps[key] = np.where((support > 0)[..., None], layer, [0., 0., 1.]).astype(np.float32)
        else:
            maps[key] = layer*w
    if __package__:
        from .portrait_fields_strain import assess
    else:
        from portrait_fields_strain import assess
    bands, strain = assess(pores, relief, root_height, tensor, interior, masks, measurements)
    maps.update(bands)
    report = dict(file='portrait-fields.npz', schema=1, coverage=_summary(masks,horizon,access,axis,shape),
                  shell=method, thickness_units='mesh world units', curvature_units='inverse mesh world units',
                  wet_line='input' if contact is not None else 'estimated medial zone',
                  strain=strain, rendered_approval=False, transport=transport(shape,masks,scatter or {}),
                  scattering_calibrated=False)
    output = Path(directory)/report['file']
    # Preserve the input finish on any failure, including disk errors.
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp)/output.name
        np.savez_compressed(path, **{k:np.asarray(v, dtype='<f4') for k,v in maps.items()})
        path.replace(output)
    # finish_maps multiplies this delta by the original full-resolution mask once.
    adjustment = .028*lips['lip_outer']-.052*lips['lip_wet']
    finish += np.where(support > 0, adjustment, 0.)
    return report
