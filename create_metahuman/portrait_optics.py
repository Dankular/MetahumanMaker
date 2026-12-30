"""Per-eye capture and optical layers for the photo worker.

All optical distances are illustrative millimetres. Positive image Y points
down. Camera and light may be supplied in the posed eye's right/down/forward
frame. Scalar camera and key yaw retain the horizontal degrees convention. No learned models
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
    a = np.asarray(yaw, dtype=float)
    if a.ndim:
        if a.shape == (3,):
            toward = _unit(a)
            right = _unit(np.cross([0.,1.,0.],toward))
            a = np.stack((right,np.cross(toward,right),toward))
        if (a.shape != (3,3) or not np.isfinite(a).all() or a[2,2] < .5-1e-8 or
                not np.allclose(a @ a.T,np.eye(3),atol=1e-5) or np.linalg.det(a) < .9999):
            raise ValueError('Expected an orthonormal, front-facing optical frame')
        return a
    if not np.isfinite(yaw) or abs(yaw) > 60:
        raise ValueError('Eye angle is outside the optical model')
    c, s = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
    return np.array([[c,0.,-s],[0.,1.,0.],[s,0.,c]])


def registration(eye, axes, camera, camera_right, key, reflection=None):
    """Convert actual positions and a posed basis into a per-eye ray frame.

    All positions must share a world frame and units. The small specular
    source may differ from the main diffuse emitter. Preserve camera roll.
    """
    eye = np.asarray(eye,float)
    axes = np.asarray(axes,float)
    if (eye.shape != (3,) or axes.shape != (3,3) or
            not np.allclose(axes @ axes.T,np.eye(3),atol=1e-5) or np.linalg.det(axes) < .9999):
        raise ValueError('Invalid posed eye frame')
    def direction(position):
        point = np.asarray(position,float)
        if point.shape != (3,) or not np.isfinite(point).all() or np.linalg.norm(point-eye)<1e-8:
            raise ValueError('Degenerate eye ray')
        return _unit(axes@(point-eye))
    view = direction(camera)
    down = _unit(np.cross(view,axes @ np.asarray(camera_right,float)))
    right = np.cross(down,view)
    sensor = frame(np.stack((right,down,view)))
    return dict(camera_basis=sensor.tolist(), key_direction=direction(key).tolist(),
                glint_direction=direction(key if reflection is None else reflection).tolist())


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
    if np.ndim(yaw)==2:
        # A registered camera has already supplied the sensor roll.
        basis = np.eye(2)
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


def _pupil(gray, valid, seed, radius):
    """Use opposite image arcs and two blur scales. Never lock to a lash edge."""
    if radius < 10:
        return None
    theta = np.arange(32)*np.pi/16.
    rays = np.column_stack((np.cos(theta),np.sin(theta)))
    masks = [(rays[:,0]*s>.68) for s in (-1,1)]+[rays[:,1]>.68]
    estimates = []
    for level in (.035,.065):
        image = gaussian_filter(gray,max(.45,level*radius))
        def find(origin, step, count, radii):
            lattice = np.arange(-count,count+1)*step
            offsets = np.stack(np.meshgrid(lattice,lattice),axis=-1).reshape(-1,2)
            samples = origin+offsets
            def read(field,d):
                points = samples[:,None,:]+d*rays
                return map_coordinates(field,points[...,::-1].transpose(2,0,1),order=1,mode='nearest')
            inside = np.median(read(image,.095*radius),axis=1)
            distance = np.linalg.norm(samples-seed,axis=1)/radius
            best = None
            for rad in radii:
                w = max(.9,.07*radius)
                good = read(valid,rad+w) & read(valid,rad-w)
                slope = read(image,rad+w)-read(image,rad-w)
                signal = np.where(good,np.clip(slope,-.04,.11),0.)
                coverage = np.sum(good & (slope>.016),axis=1)
                arc = np.min([np.mean(signal[:,mask],axis=1) for mask in masks],axis=0)
                loss = .55*signal.mean(1)+.35*arc+.10*np.sort(signal,axis=1)[:,10]-.11*inside
                j = np.argmax(loss-.01*distance)
                result = (float(loss[j]-.01*distance[j]),samples[j],float(rad),
                          float(arc[j]),int(coverage[j]),float(inside[j]),float(distance[j]))
                if best is None or result[0]>best[0]:
                    best = result
            return best
        coarse = find(seed,.055*radius,7,np.linspace(max(2.4,.15*radius),.41*radius,9))
        fine = find(coarse[1],.01*radius,5,np.maximum(2.4,coarse[2]+np.arange(-3,4)*radius*.009))
        _,center,rad,arc,coverage,core,offset = fine
        if arc < .018 or coverage<21 or core>.34 or offset>.4 or not .135<=rad/radius<=.414:
            return None
        # Clipped gradients tolerate stray eyelashes in the search but can
        # leave a plateau around a crisp pupil. Refine against the actual edge
        # on independent rays and discard isolated radial outliers.
        bounded = rad<=2.4+1e-6
        offsets = np.linspace(-2.5,2.5,41)
        grid = center+(rad+offsets[:,None,None])*rays
        coords = grid[...,::-1].transpose(2,0,1)
        sample = map_coordinates(image,coords,order=1,mode='nearest')
        support = map_coordinates(valid,coords,order=1,mode='nearest')
        slope = np.where(support[:-8] & support[8:],sample[8:]-sample[:-8],0.)
        peak = slope.argmax(0)
        eligible = (peak>0) & (peak<len(slope)-1) & (slope.max(0)>.02)
        if eligible.sum()>=18:
            displacement = offsets[peak+4]
            matrix = np.column_stack((rays,np.ones(len(rays))))
            for _ in range(2):
                coefficients = np.linalg.lstsq(matrix[eligible],displacement[eligible],rcond=None)[0]
                eligible &= np.abs(matrix@coefficients-displacement)<.60
            if (eligible.sum()>=18 and np.linalg.norm(coefficients[:2])<=1.2 and
                    abs(coefficients[2])<=1.65 and not bounded):
                center = center+coefficients[:2]
                rad = float(rad+coefficients[2])
        estimates.append((center,rad,coverage))
    a,b = estimates
    if abs(a[1]-b[1])>.06*radius:
        return None
    return dict(pixel=a[0], radius_px=a[1], rays=min(a[2],b[2]),
                spread_px=float(np.linalg.norm(a[0]-b[0])))


def _spot(gray, valid, pixels, radius):
    """Reject multiple bright components and test localization across thresholds."""
    local = gaussian_filter(gray,max(1.3,.15*radius))
    residual = gray-local
    eligible = valid & (gray>.48) & (residual>.11)
    if not eligible.any():
        return None
    peak = float(gray[eligible].max())
    if peak < .6:
        return None
    centers = []
    for ratio in (.70,.78,.85):
        clusters,count = label(eligible & (gray>=ratio*peak),np.ones((3,3)))
        options = []
        for i in range(1,count+1):
            selected = clusters==i
            if selected.sum() < 2:
                continue
            weights = residual[selected]
            loc = np.average(pixels[selected],axis=0,weights=weights**2)
            if selected.sum()>.15*radius**2:
                return None
            options.append((loc,int(selected.sum()),float(weights.sum())))
        options.sort(key=lambda t:-t[2])
        if not options or (len(options)>1 and options[1][2]>=.2*options[0][2]):
            return None
        centers.append(options[0][:2])
    loc,area = centers[1]
    return dict(pixel=loc,area_px=area,peak=peak,
                spread_px=max(float(np.linalg.norm(a[0]-b[0])) for a in centers for b in centers))


def _observations(fit, witness=None):
    """Resolve pupil and highlight independently. Retain the measured uncertainty."""
    radius = fit['radius']
    at = np.floor(fit['centre']).astype(int)
    n = int(np.ceil(1.25*radius))
    axis = np.arange(-n,n+1)
    offset = at-n+.5
    pixels = at+np.stack(np.meshgrid(axis,axis),axis=-1)+.5
    sample, valid = _sample(fit,pixels)
    top, bottom, inside = _bounds(fit,pixels)
    valid &= inside & (np.minimum(top,bottom)>.025)
    gray = sample @ LUMA
    disc = np.linalg.norm(pixels-fit['centre'],axis=-1)<.9*radius
    spot = _spot(gray,valid & disc,pixels,radius)
    pupil = _pupil(gray,valid,fit['centre']-offset,radius)
    if pupil is not None:
        pupil['pixel'] += offset
    if witness is not None:
        point = np.asarray(witness['pixel'],float)
        spread = float(witness['spread'])
        if point.shape!=(2,) or not np.isfinite(point).all() or not 0<=spread<=radius:
            raise ValueError('Invalid pupil witness')
        if pupil is not None:
            pupil['witness_error_px'] = float(np.linalg.norm(point-pupil['pixel']))
            pupil['spread_px'] = max(pupil['spread_px'],spread,pupil['witness_error_px'])
        elif witness['support']>=22 and np.linalg.norm(point-fit['centre'])<.4*radius:
            pupil = dict(pixel=point,rays=int(witness['support']),spread_px=spread,external_only=True)
    result = {}
    for name, obs in [('pupil',pupil),('glint',spot)]:
        if obs is None:
            result[name] = None
            result[name+'_quality'] = dict(status='ambiguous')
            continue
        limit = .5 if name=='glint' else max(.75,radius*.055)
        usable = obs['spread_px']<=limit
        point = obs.pop('pixel')
        # A pupil at the search floor is only a candidate, even if the two
        # smoothing scales hit the same bound. Upscaling cannot resolve it.
        bounded = name=='pupil' and obs.get('radius_px',3.)<=2.4+1e-6
        usable &= not bounded
        result[name] = point if usable else None
        result[name+'_quality'] = dict(**obs,pixel=point.tolist(),
            status='resolved' if usable else ('resolution_limit' if bounded else 'unstable'),
            subpixel=bool(usable and obs['spread_px']<=.5 and not obs.get('external_only')))
    return result


def _tear(fit):
    """Find a narrow bright ridge along the lower lid. A mask alone proves nothing."""
    radius = fit['radius']
    samples = []
    for a,b in zip((0,5,4),(5,4,3)):
        delta = fit['lid'][b]-fit['lid'][a]
        tangent = _unit(delta)
        normal = np.array([tangent[1],-tangent[0]])
        if normal @ fit['axes'][1]>0:
            normal *= -1
        count = int(np.linalg.norm(delta)/2)
        if count==0:
            continue
        path = fit['lid'][a]+(np.arange(count)[:,None]+.5)/count*delta
        offsets = np.arange(-2.,max(2.5,radius*.17)+1.5,.25)
        grid = path[:,None,:]+normal*offsets[:,None]
        rgb,visible = _sample(fit,grid)
        y = rgb @ LUMA
        slope = y[:,4:-4]-np.maximum(y[:,:-8],y[:,8:])
        index = slope.argmax(1)
        for j,k in enumerate(index):
            if (not visible[j].all() or slope[j,k]<.045 or y[j,k+4]<.38 or
                    offsets[k+4]<0. or k==slope.shape[1]-1):
                continue
            # A second, broader probe tests whether the edge moves with scale.
            second = y[j,6:-6]-np.maximum(y[j,:-12],y[j,12:])
            h = int(second.argmax())
            if second[h]>.045 and abs(k+4-h-6)<=2:
                samples.append((a,j,float(offsets[k+4]),float(slope[j,k])))
    supported = [v for i,v in enumerate(samples) if any(
        u[0]==v[0] and abs(v[1]-u[1])==1 and abs(v[2]-u[2])<=.75 for u in samples)]
    ok = len(supported)>=4 and len({v[0] for v in supported})>=2
    return dict(status='ridge' if ok else 'insufficient',supported=len(supported),
                offset_px=[v[2] for v in supported],contrast=[v[3] for v in supported])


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


def sclera(albedo, normal, *, moisture=1., vessels=1.):
    """Keep authored vessel positions and packed channels in a rotating globe UV.

    Inputs are sampled linear RGBA, normal XY is encoded as (N+1)/2.
    No screen-space lid or caruncle data belongs in these textures.
    """
    color, bump = (np.asarray(a,np.float32) for a in (albedo,normal))
    if (color.ndim!=3 or color.shape[-1]!=4 or min(color.shape[:2])<32 or
            bump.shape!=color.shape or any(not np.isfinite(a).all() or a.min()<0. or a.max()>1.
            for a in (color,bump)) or not 0<=moisture<=1 or not 0<=vessels<=1):
        raise ValueError('Expected two co-registered linear RGBA samplers and unit strengths')
    red = color[...,0]-.5*(color[...,1]+color[...,2])
    scale = min(red.shape)/1024.
    ridge = gaussian_filter(red,max(.45,.8*scale))-gaussian_filter(red,max(1.3,5.*scale))
    line = _smooth(ridge,.006,.035)*_smooth(red,.025,.13)
    edited = color.copy()
    edited[...,1:3] *= (1.-.24*vessels*line)[...,None]
    liquid = .35*moisture*gaussian_filter(line,max(.75,1.35*scale))
    dy,dx = np.gradient(liquid)
    wet = bump.copy()
    wet[...,:2] = np.clip(bump[...,:2]-.5*np.stack((dx,dy),axis=-1),0.,1.)
    return wet,edited,dict(vessel_texels=int((line>.1).sum()),peak_slope=float(np.hypot(dx,dy).max()),
                           moisture=float(moisture),vessels=float(vessels))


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


def _metrics(fit, meta):
    """Keep photo localization, rig predictions and optical transfer separate."""
    m = fit['marks']
    row = dict(pupil=m['pupil_quality'],glint=m['glint_quality'],tear=_tear(fit),
               radius_px=float(fit['radius']),width_px=float(np.linalg.norm(fit['lid'][3]-fit['lid'][0])))
    camera = frame(fit['yaw'])
    if 'camera_basis' in meta:
        row['camera_basis'] = camera.tolist()
    if fit['key'] is not None:
        row['key_direction'] = frame(fit['key'])[2].tolist()
    if fit['reflection'] is not None:
        row['glint_direction'] = frame(fit['reflection'])[2].tolist()
        row['glint_source'] = meta.get('glint_source','key')
    if 'cornea_origin_px' not in meta:
        return row
    origin = np.asarray(meta['cornea_origin_px'],float)
    scale = float(meta['px_per_mm'])
    if (origin.shape!=(2,) or not np.isfinite(origin).all() or
            not np.isfinite(scale) or scale<=0 or 'camera_basis' not in meta):
        raise ValueError('Missing calibrated scale, image origin or ray frame')
    row.update(cornea_origin_px=origin.tolist(),px_per_mm=scale)
    center,valid = project(np.zeros(2),camera)
    for name,prediction in [('pupil',center if valid else None),
                            ('glint',glint(camera,fit['reflection']) if fit['reflection'] is not None else None)]:
        if prediction is None:
            continue
        location = origin+prediction*scale
        mark = row[name]
        mark['predicted_px'] = location.tolist()
        if m[name] is None:
            continue
        residual = location-m[name]
        mark['error_px'] = residual.tolist()
        mark['within_half_pixel'] = bool(mark['subpixel'] and np.linalg.norm(residual)<=.5)
        if name=='pupil' and row['width_px']>1:
            row['gaze_error_widths'] = (residual/row['width_px']).tolist()
    return row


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
    For posed data pass the result of registration() for each anatomical side.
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
            yaw = optics.get('camera_basis',optics.get('yaw',0.))
            direction = frame(yaw)[2]
            fit = _fit(image,points,side,yaw)
            if fit is None:
                row['reason'] = 'Insufficient optical support'
                continue
            fit['marks'] = _observations(fit,optics.get('witness'))
            fit['key'] = optics.get('key_direction',optics.get('key'))
            fit['reflection'] = optics.get('glint_direction',fit['key'])
            fit['colour'],fit['valid'] = _annulus(fit,size)
            covered = int(fit['valid'].sum())
            row.update(status='observed' if covered >= 24 else 'unavailable',
                       yaw=float(np.degrees(np.arctan2(direction[0],direction[2]))),
                       pitch=float(np.degrees(np.arcsin(direction[1]))),
                       yaw_assumed='yaw' not in optics and 'camera_basis' not in optics,
                       observed_pixels=source['pixels'], **_metrics(fit,optics),
                       sectors=source['angular_sectors'], covered_texels=covered, **_arc(fit))
            if covered >= 24:
                observations[-1] = (row,fit)
    report = dict(file='portrait-optics.npz', schema=2, size=size, eyes={}, rendered_approval=False,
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
            if target is donor or 'camera_basis' in target:
                optical = layers(size,phase=.07 if side=='L' else 0.,yaw=fit['yaw'],
                                 key=fit['key'] if fit['key'] is not None else 32.)
                target.update(shadow_texels=int(optical['shadow'].sum()),key_assumed=fit['key'] is None,
                              parallax_peak_mm=float(np.linalg.norm(optical['parallax'],axis=-1).max()))
                optical.update(film(fit,size))
                prefix = side+'_' if target is donor else side+'_view'+str(target['index'])+'_'
                target['field_prefix'] = prefix
                if target is donor:
                    record.update(shadow_texels=target['shadow_texels'],key_assumed=target['key_assumed'])
                    optical.update(observed_srgb=chosen['colour'], observed=chosen['valid'])
                maps.update({prefix+name:field for name,field in optical.items()})
            if target is donor:
                continue
            use = chosen['valid'] & fit['valid']
            target.update(_project_marks(chosen,fit,fit['reflection']), common_texels=int(use.sum()))
            if use.sum() >= 24:
                target['observed_rgb_error'] = float(np.mean(np.abs(chosen['colour'][use]-fit['colour'][use])))
    output = Path(directory)/report['file']
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp)/output.name
        np.savez_compressed(path, **maps)
        path.replace(output)
    return report
