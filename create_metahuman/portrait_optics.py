"""Per-eye capture and optical layers for the photo worker.

All optical distances are illustrative millimetres. Positive image Y points
down. Camera and key yaw are in degrees in the eye frame. No learned models
or global identity textures are required. The fitted annulus stays sparse.
"""
from pathlib import Path
import tempfile

import numpy as np
from scipy.ndimage import gaussian_filter, label, map_coordinates

if __package__:
    from .photo_eye_core import iris_guidance
else:
    from photo_eye_core import iris_guidance


CORNEA = 7.8
DEPTH = 3.1
IRIS = 5.25
INDEX = 1.336
EYES = {'R': (468, (33,160,158,133,153,144), 133),
        'L': (473, (362,385,387,263,373,380), 362)}
LUMA = np.array([.2126,.7152,.0722], dtype=np.float32)


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def _smooth(x, a, b):
    t = np.clip((x-a)/(b-a), 0., 1.)
    return t*t*(3.-2.*t)


def frame(yaw):
    if not np.isfinite(yaw) or abs(yaw) > 60:
        raise ValueError('Eye angle is outside the optical model')
    c, s = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
    return np.array([[c,0.,-s],[0.,1.,0.],[s,0.,c]])


def trace(sensor, yaw=0.):
    """Trace through a spherical air interface once, returning planar iris hits."""
    uv = np.asarray(sensor, dtype=float)
    axes = frame(yaw)
    axial = np.sqrt(np.maximum(0., CORNEA**2-np.square(uv).sum(-1)))
    normal = (uv @ axes[:2]+axial[..., None]*axes[2])/CORNEA
    cosine = axial[..., None]/CORNEA
    k = np.sqrt(1.-(1.-cosine*cosine)/INDEX**2)
    ray = -axes[2]/INDEX+(cosine/INDEX-k)*normal
    hit = CORNEA*normal
    t = (CORNEA-DEPTH-hit[..., 2])/np.minimum(ray[..., 2], -1e-9)
    valid = (axial > .1*CORNEA) & (t >= 0.) & (ray[..., 2] < -.15)
    return hit[..., :2]+t[..., None]*ray[..., :2], valid, normal, ray


def project(points, yaw=0., height=0.):
    """Project fixed iris points back through the same interface by Newton iteration."""
    xy = np.asarray(points, dtype=float)
    axes = frame(yaw)
    z = np.asarray(CORNEA-DEPTH+height)
    uv = xy @ axes[:2,:2].T+z[..., None]*axes[:2,2]
    def residual(q):
        _, _, n, ray = trace(q, yaw)
        t = (z-CORNEA*n[..., 2])/np.minimum(ray[..., 2], -1e-9)
        return CORNEA*n[..., :2]+ray[..., :2]*t[..., None]-xy
    e = 2e-4
    for _ in range(7):
        loss = residual(uv)
        dx, dy = ((residual(uv+step)-loss)/e for step in np.eye(2)*e)
        det = dx[..., 0]*dy[..., 1]-dx[..., 1]*dy[..., 0]
        inv = np.where(np.abs(det) > 1e-8, det, 1.)
        step = np.stack((loss[..., 0]*dy[..., 1]-loss[..., 1]*dy[..., 0],
                         dx[..., 0]*loss[..., 1]-dx[..., 1]*loss[..., 0]), axis=-1)
        uv -= np.clip(step/inv[..., None], -.9, .9)
    _, ok, _, _ = trace(uv, yaw)
    return uv, ok & (np.linalg.norm(residual(uv), axis=-1) < 1e-5)


def glint(yaw, key):
    """Projected specular half vector for a smooth spherical coat and one distant key."""
    view = frame(yaw)
    return CORNEA*_unit(view[2]+frame(key)[2]) @ view[:2].T


def fibres(xy, phase=0.):
    """Synthetic radial relief. No brightness, pupil colour or reflection enters the height."""
    x, y = np.moveaxis(xy, -1, 0)
    r = np.hypot(x, y)
    angle = np.arctan2(y, x)+phase
    weight = _smooth(r, 1.75, 2.45)*(1.-_smooth(r, 4.65, IRIS))
    return .024*weight*(np.sin(73*angle+.8*np.sin(7*r))+.33*np.sin(181*angle+2*r))


def _normals(h, pitch):
    dy, dx = np.gradient(h, pitch)
    return _unit(np.stack((-dx, -dy, np.ones_like(h)), axis=-1)).astype(np.float32)


def layers(size=192, *, phase=0., yaw=0., key=32.):
    """Evaluate the two interfaces independently at a fixed pupil."""
    if type(size) is not int or not 48 <= size <= 512 or not np.isfinite(phase):
        raise ValueError('Invalid optical atlas')
    pitch = 2*IRIS/size
    axis = (np.arange(size)+.5-size*.5)*pitch
    xy = np.stack(np.meshgrid(axis,axis), axis=-1)
    height = fibres(xy, phase)
    active = np.linalg.norm(xy,axis=-1) < IRIS
    base, v0 = project(xy, yaw)
    raised, v1 = project(xy, yaw, height)
    _, _, cornea, _ = trace(base, yaw)
    # The radial fibre normal cannot affect the corneal specular ray.
    inner = _normals(height, pitch)
    incidence, ok = project(xy, key, height)
    _, _, _, incoming = trace(incidence, key)
    toward = -incoming
    shadow = np.zeros_like(height, bool)
    for t in np.linspace(.005, .32, 24):
        sample = xy+t*toward[..., :2]
        shadow |= fibres(sample, phase) > height+t*toward[..., 2]+.0001
    seen = active & v0 & v1
    lit = active & ok
    neutral = np.array([0.,0.,1.])
    return dict(height=height.astype(np.float32),
                iris_normal=inner,
                cornea_normal=np.where(seen[...,None], cornea, neutral).astype(np.float32),
                parallax=np.where(seen[...,None], raised-base, 0.).astype(np.float32),
                shadow=shadow & lit, lit=lit, visible=seen)


def _fit(image, points, side, yaw):
    iris, lid, inner = EYES[side]
    centre = points[iris]
    ring = points[iris+1:iris+5]
    span = ring[0]-ring[2]
    radius = np.linalg.norm(span)/2
    if radius < 5:
        return None
    x_axis = span/(2.*radius)
    y_axis = x_axis[::-1]*[-1.,1.]
    if y_axis @ (ring[3]-ring[1]) < 0:
        y_axis *= -1
    basis = np.stack((x_axis,y_axis))
    rim, ok = project(np.array([[IRIS,0.],[-IRIS,0.],[0.,IRIS],[0.,-IRIS]]), yaw)
    if not ok.all():
        return None
    front = .5*(rim[0]+rim[1])
    scale = 2*radius/np.linalg.norm(rim[0]-rim[1])
    return dict(rgb=image, centre=centre, radius=radius, axes=basis, yaw=yaw,
                origin=front, scale=scale, lid=points[list(lid)], inner=points[inner])


def _pixels(fit, sensor):
    return fit['centre']+(sensor-fit['origin']) @ fit['axes']*fit['scale']


def _sample(fit, pixels):
    image = fit['rgb']
    coords = np.moveaxis(pixels[..., ::-1]-.5, -1, 0)
    sampled = np.stack([map_coordinates(c,coords,order=1,mode='nearest',output=np.float32)
                        for c in np.moveaxis(image,-1,0)],axis=-1)/255.
    valid = np.all((pixels >= .5) & (pixels <= np.array(image.shape[1::-1])-.5),axis=-1)
    return sampled, valid


def _bounds(fit, pixels):
    """Signed vertical distances to the two measured lid arcs in iris radii."""
    def local(value):
        return (value-fit['centre']) @ fit['axes'].T/fit['radius']
    lid = local(fit['lid'])
    x, y = np.moveaxis(local(pixels),-1,0)
    def line(ids):
        a,b = lid[ids].T
        order = np.argsort(a)
        return np.interp(x,a[order],b[order])
    upper = line([0,1,2,3])
    lower = line([3,4,5,0])
    inside = (x > min(lid[0,0],lid[3,0])) & (x < max(lid[0,0],lid[3,0]))
    return y-upper, lower-y, inside


def _observations(fit):
    """Sparse valid aperture. Detect a dark connected pupil and isolated light spots."""
    axis = np.linspace(-1.25,1.25,121)
    raw = np.stack(np.meshgrid(axis,axis),axis=-1)
    pixels = fit['centre']+raw*fit['radius']
    sample, valid = _sample(fit,pixels)
    low, high, inside = _bounds(fit,pixels)
    valid &= inside & (np.minimum(low,high) > .06)
    luma = sample @ LUMA
    distance = np.linalg.norm(raw,axis=-1)
    iris = valid & (distance > .53) & (distance < .85)
    if iris.sum() < 32:
        return dict(pupil=None,glint=None)
    def component(mask, centred):
        clusters, count = label(mask)
        candidates = []
        for i in range(1,count+1):
            selected = clusters==i
            area = selected.sum()
            if area < (35 if centred else 3) or area > (1700 if centred else 300):
                continue
            if centred and np.linalg.norm(raw[selected].mean(0)) > .24:
                continue
            candidates.append(pixels[selected].mean(0))
        return candidates[0] if len(candidates)==1 else None
    pupil = component(valid & (distance < .58) & (luma < np.median(luma[iris])*.45), True)
    spot = component(valid & (distance < .9) & (luma > .62) &
                     (luma-gaussian_filter(luma,3.) > .18), False)
    return dict(pupil=pupil,glint=spot)


def _annulus(fit, size):
    axis = ((np.arange(size)+.5)/size*2.-1.)*IRIS
    xy = np.stack(np.meshgrid(axis,axis),axis=-1)
    radius = np.linalg.norm(xy,axis=-1)/IRIS
    screen, ok = project(xy, fit['yaw'])
    pixels = _pixels(fit,screen)
    rgb, visible = _sample(fit,pixels)
    top,bottom,inside = _bounds(fit,pixels)
    use = ok & visible & inside & (np.minimum(top,bottom) > .08) & (radius > .5) & (radius < .88)
    gray = rgb @ LUMA
    if use.any():
        black, white = np.quantile(gray[use],(.1,.8))
        use &= (gray >= max(.015,black)) & (gray <= min(.85,white)) & (rgb.max(-1) < .96)
    # Sparse samples from the inverse projection. Hidden and specular texels
    # retain a zero support flag and must never be treated as black pigment.
    return np.where(use[...,None],rgb,0.).astype(np.float32), use


def film(fit, size=192, closure=0.):
    """Image-registered wet line, conjunctival ridges and inner canthus mask.

    This atlas follows the lid, never the rotating iris. Closure moves the
    upper boundary towards the lower one and attenuates the exposed film.
    """
    if not 0 <= closure <= 1:
        raise ValueError('Invalid blink phase')
    extent = max(2.5, np.max(np.linalg.norm(fit['lid']-fit['centre'],axis=1))/fit['radius']+.2)
    axis = ((np.arange(size)+.5)/size*2.-1.)*extent
    uv = np.stack(np.meshgrid(axis,axis),axis=-1)
    pixels = fit['centre']+uv @ fit['axes']*fit['radius']
    top,bottom,inside = _bounds(fit,pixels)
    top -= closure*(top+bottom)
    rgb,valid = _sample(fit,pixels)
    aperture = inside*valid*_smooth(np.minimum(top,bottom),0.,.065)
    wet = aperture*np.exp(-((bottom-.06)/.042)**2)
    inner = (fit['inner']-fit['centre']) @ fit['axes'].T/fit['radius']
    d = (uv-inner)/[.42,.25]
    corner = aperture*np.exp(-np.sum(d*d,axis=-1))
    white = aperture*_smooth(np.linalg.norm(uv,axis=-1),1.,1.13)
    # Source red-ridge contrast drives a shallow moisture ripple. Do not copy
    # red skin, saturated highlights or the dark outline of the lashes.
    redness = rgb[...,0]-.5*(rgb[...,1]+rgb[...,2])
    ridge = gaussian_filter(redness,.65)-gaussian_filter(redness,2.4)
    veins = (white*(1.-corner)*_smooth(redness,.018,.13)*_smooth(ridge,.004,.042)
             *_smooth(rgb @ LUMA,.16,.35)*(rgb.max(-1)<.97))
    height = .004*veins+.018*wet+.028*corner
    normal = _normals(height,2.*extent/size)
    normal[aperture <= 0] = (0.,0.,1.)
    return dict(wet_line=wet.astype(np.float32), corner=corner.astype(np.float32),
                vessels=veins.astype(np.float32), moisture_normal=normal,
                film_support=aperture.astype(np.float32), film_extent=np.float32(extent))


def _project_marks(source, target, key):
    output = dict(pupil_px=None, gaze_in_widths=None, glint_px=None)
    a, b = source['marks'], target['marks']
    if a['pupil'] is not None and b['pupil'] is not None:
        sensor = (a['pupil']-source['centre']) @ source['axes'].T/source['scale']+source['origin']
        canonical, ok, _, _ = trace(sensor, source['yaw'])
        projected, visible = project(canonical, target['yaw'])
        if ok and visible:
            residual = _pixels(target,projected)-b['pupil']
            width = np.linalg.norm(target['lid'][3]-target['lid'][0])
            output['pupil_px'] = residual.tolist()
            if width > 1:
                output['gaze_in_widths'] = (residual/width).tolist()
    if key is not None and b['glint'] is not None:
        output['glint_px'] = (_pixels(target,glint(target['yaw'],key))-b['glint']).tolist()
    return output


def _arc(fit):
    """Use unsolved radial samples rather than the four fitted rim points."""
    angle = (np.arange(72)+.5)*np.pi/36
    axis = np.stack((np.cos(angle),np.sin(angle)),axis=-1)
    rim, valid = project(axis*IRIS, fit['yaw'])
    target = _pixels(fit,rim)
    direction = _unit(target-fit['centre'])
    delta = np.linspace(-.20,.20,21)*fit['radius']
    samples = target[:,None,:]+direction[:,None,:]*delta[None,:,None]
    top,bottom,inside = _bounds(fit,samples)
    rgb, ok = _sample(fit,samples)
    support = inside & ok & (np.minimum(top,bottom) > .08)
    slope = np.where(support[:,2:] & support[:,:-2], (rgb[:,2:]-rgb[:,:-2]) @ LUMA, -1.)
    hit = slope.argmax(1)
    keep = valid & (slope.max(1) > .035) & (hit > 0) & (hit < slope.shape[1]-1)
    return dict(arc_samples=int(keep.sum()), arc_p90_px=float(np.percentile(
        np.abs(delta[hit[keep]+1]),90)) if keep.sum() >= 6 else None)


def bake(directory, eye_views, *, size=192):
    """Write side-specific optical maps once for a primary and its independent supports.

    Each entry is (RGB8, 478x2 pixel landmarks[, {'yaw': degrees, 'key': degrees}]).
    Angles are optional and can also be keyed separately by anatomical side.
    """
    if type(size) is not int or not 48 <= size <= 512:
        raise ValueError('Invalid optical resolution')
    prepared = {'L':[], 'R':[]}
    for view_index, view in enumerate(eye_views):
        image, points = np.asarray(view[0]), np.asarray(view[1],float)
        meta = view[2] if len(view) == 3 else {}
        guide = iris_guidance(image,points)
        for side, (centre, _, _) in EYES.items():
            observations = prepared[side]
            row = dict(index=view_index, status='unavailable')
            observations.append((row, None))
            if not guide.get('eyes') or points[468,0] == points[473,0]:
                continue
            name = 'image_left' if points[centre,0] == min(points[468,0],points[473,0]) else 'image_right'
            source = guide['eyes'][name]
            if source['status'] != 'observed':
                row['reason'] = source.get('reason','Occluded iris')
                continue
            optics = meta.get(side,meta)
            yaw = float(optics.get('yaw',0.))
            fit = _fit(image,points,side,yaw)
            if fit is None:
                row['reason'] = 'Insufficient optical support'
                continue
            fit['marks'] = _observations(fit)
            fit['key'] = optics.get('key')
            fit['colour'],fit['valid'] = _annulus(fit,size)
            covered = int(fit['valid'].sum())
            row.update(status='observed' if covered >= 24 else 'unavailable',
                       yaw=yaw, yaw_assumed='yaw' not in optics, observed_pixels=source['pixels'],
                       sectors=source['angular_sectors'], covered_texels=covered, **_arc(fit))
            if covered >= 24:
                observations[-1] = (row,fit)
    report = dict(file='portrait-optics.npz', schema=1, size=size, eyes={}, rendered_approval=False,
                  model='spherical cornea, synthetic fibre depth, sparse observed sRGB annulus')
    maps = {}
    for side, rows in prepared.items():
        available = [(r,fit) for r,fit in rows if fit is not None]
        record = report['eyes'][side] = dict(views=[r for r,_ in rows],donor=None)
        if not available:
            continue
        donor, chosen = max(available,key=lambda a:(a[0]['observed_pixels'],a[0]['sectors']))
        record['donor'] = donor['index']
        for target, fit in available:
            if target is donor:
                continue
            use = chosen['valid'] & fit['valid']
            target.update(_project_marks(chosen,fit,fit['key']), common_texels=int(use.sum()))
            if use.sum() >= 24:
                target['observed_rgb_error'] = float(np.mean(np.abs(chosen['colour'][use]-fit['colour'][use])))
        optical = layers(size,phase=.07 if side=='L' else 0.,yaw=chosen['yaw'],
                         key=chosen['key'] if chosen['key'] is not None else 32.)
        record.update(shadow_texels=int(optical['shadow'].sum()), key_assumed=chosen['key'] is None)
        optical.update(film(chosen,size), observed_srgb=chosen['colour'], observed=chosen['valid'])
        maps.update({side+'_'+name:field for name,field in optical.items()})
    output = Path(directory)/report['file']
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp)/output.name
        np.savez_compressed(path, **maps)
        path.replace(output)
    return report
