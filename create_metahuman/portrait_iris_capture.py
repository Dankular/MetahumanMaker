"""Transfer a sparse observed iris through one corneal interface per camera.

Work in sensor pixels. Each donor sample retains its actual RGB and real
support, independently of the synthetic fibre height and the corneal glint.
An apparent scale from the donor is an optional diagnostic. Never infer it
from the target or substitute it for the calibrated camera.
"""
import numpy as np
from scipy.ndimage import binary_dilation, map_coordinates

if __package__:
    from . import portrait_optics as op
else:
    import portrait_optics as op


def _surface(field,xy,order):
    a = np.asarray(field)
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or not 48<=a.shape[0]<=1024 or not np.isfinite(a).all():
        raise ValueError('Expected a finite square iris layer')
    coords = ((xy[:,::-1]/(2.*op.IRIS)+.5)*len(a)-.5).T
    return map_coordinates(a,coords,order=order,mode='constant',cval=0.,output=float)


def _optical(row):
    basis = op.frame(row['camera_basis'])
    origin = np.asarray(row['cornea_origin_px'],float)
    pitch = float(row['px_per_mm'])
    if (row.get('yaw_assumed') or origin.shape!=(2,) or not np.isfinite(origin).all()
            or not np.isfinite(pitch) or pitch<=0):
        raise ValueError('Require a registered sensor model')
    return basis,origin,pitch


def camera(rgb, landmarks, side, row):
    """Keep aperture observations separate from the independent pose model."""
    picture = np.asarray(rgb)
    points = np.asarray(landmarks,float)
    if (picture.dtype!=np.uint8 or picture.ndim!=3 or picture.shape[-1]!=3 or
            points.shape!=(478,2) or not np.isfinite(points).all() or side not in op.EYES):
        raise ValueError('Expected RGB8 pixels and 478 measured sensor landmarks')
    basis,origin,pitch = _optical(row)
    fit = op._fit(picture,points,side,basis)
    if fit is None or abs(fit['radius']-row['radius_px'])>.01:
        raise ValueError('Different measured eye')
    # Crop only the numerical sampling grid. Store pixels in sensor coordinates.
    center,r = fit['centre'],fit['radius']
    lo = np.maximum(0,np.floor(center-2.5*r).astype(int))
    hi = np.minimum(picture.shape[1::-1],np.ceil(center+2.5*r).astype(int))
    if min(hi-lo)<8:
        raise ValueError('Eye outside registered camera')
    patch = picture[lo[1]:hi[1],lo[0]:hi[0]]
    y,x = np.indices(patch.shape[:2])
    pixels = np.stack((x,y),axis=-1)+lo+.5
    top,low,inside = op._bounds(fit,pixels)
    opened = inside & (np.minimum(top,low)>.08)
    rho = np.linalg.norm(pixels-center,axis=-1)/r
    gray = patch@op.LUMA
    support = opened & (rho>.48) & (rho<.91)
    level = float(np.median(gray[support])) if support.any() else 0.
    bright = ((rho<1.08)&(gray>max(90.,level+44.))) | (patch.max(-1)>=245)
    glint = row.get('glint',{})
    if glint.get('pixel') is not None:
        extent = max(1.5,np.sqrt(max(1,glint.get('area_px',1))/np.pi))
        bright |= np.linalg.norm(pixels-glint['pixel'],axis=-1)<=extent
    rejected = binary_dilation(bright,iterations=max(1,int(round(.04*r))))
    valid = support & ~rejected & (gray>6.)
    return dict(side=side,fit=fit,origin=origin,pitch=pitch,row=row,pixels=pixels,lo=lo,
                rgb=patch,glare=rejected,valid=valid,occluded=((rho>.48)&(rho<.91)&~opened))


def extract(view, height, observed):
    """Trace one ray per actual visible donor pixel, then intersect its relief.

    Fixed-point height refinement moves along the same refracted ray. There
    is no second cornea and no use of brightness to invent fibre depth.
    """
    if (np.shape(height)!=np.shape(observed) or np.max(np.abs(height))>.12
            or np.asarray(observed).dtype!=np.bool_):
        raise ValueError('Expected separate bounded relief and boolean support')
    fit = view['fit']
    valid = view['valid']
    pixels = view['pixels'][valid]
    uv = (pixels-fit['centre'])@fit['axes'].T/fit['scale']+fit['origin']
    flat,ok,_,direction = op.trace(uv,fit['yaw'])
    xy = flat.copy()
    for _ in range(3):
        z = _surface(height,xy,1)
        xy = flat+direction[:,:2]*(z/np.minimum(-.15,direction[:,2]))[:,None]
    radius = np.linalg.norm(xy,axis=1)/op.IRIS
    keep = ok & (radius>.50)&(radius<.88)&(_surface(observed,xy,0)>.5)
    return dict(side=view['side'],source=view['row']['index'],sensor=pixels[keep],points=xy[keep],
                height=z[keep],rgb=view['rgb'][valid][keep],rays=len(pixels),
                scale=float(fit['scale']/view['pitch']),
                occluded=int(view['occluded'].sum()),glare=int(view['glare'].sum()))


def _model(view,factor):
    fit = view['fit']
    basis,origin,pitch = _optical(view['row'])
    pupil,visible = op.project(np.zeros(2),basis)
    if not visible:
        raise ValueError('Pupil is outside the optical model')
    # Scale the apparent iris about its independently projected pupil.
    # Never shift the gaze, glint or sensor to match the target landmarks.
    center = origin+pupil*pitch
    apparent = pitch*factor
    rim,ok = op.project(np.array([[op.IRIS,0.],[-op.IRIS,0.]]),basis)
    radius = float(.5*apparent*np.linalg.norm(rim[0]-rim[1]))
    if not ok.all() or not np.isfinite(radius) or radius<=0.:
        raise ValueError('Unsupported optical radius')
    return dict(fit,centre=center,scale=apparent,origin=pupil,radius=radius)


def _residual(model,view):
    row = view['row']
    image = view['rgb'].astype(np.float32)
    image[view['glare']] = np.nan
    local = dict(model,rgb=image,centre=model['centre']-view['lo'],lid=model['lid']-view['lo'])
    report = op._arc(local)
    report.update(predicted_radius_px=model['radius'],observed_radius_px=float(view['fit']['radius']),
                  radius_error_px=float(model['radius']-view['fit']['radius']))
    for key in ('pupil','glint'):
        measured = row.get(key,{})
        observation = dict(status=measured.get('status','unavailable'))
        if key=='glint':
            if row.get('glint_direction') is None:
                report[key] = dict(status='no_light')
                continue
            predicted = view['origin']+op.glint(model['yaw'],row['glint_direction'])*view['pitch']
        else:
            predicted = model['centre']
        observation.update(predicted_px=predicted.tolist(),within_half_pixel=False)
        if measured.get('status')=='resolved' and measured.get('pixel') is not None:
            residual = predicted-np.asarray(measured['pixel'],float)
            if residual.shape!=(2,) or not np.isfinite(residual).all():
                raise ValueError('Invalid observed eye feature')
            observation.update(error_px=residual.tolist(),
                               within_half_pixel=bool(measured.get('subpixel') and np.linalg.norm(residual)<=.5))
            if key=='pupil':
                width = np.linalg.norm(model['lid'][3]-model['lid'][0])
                if width>1.:
                    report['gaze_error_widths'] = (residual/width).tolist()
        report[key] = observation
    return report


def project(donor, view, *, donor_scale=False):
    """Project the sparse RGB and relief samples once, preserving holes.

    Return sparse sensor coordinates plus donor indices for layering. The
    colour error uses at most one independent sample per output sensor pixel.
    """
    if donor['side']!=view['side']:
        raise ValueError('Never transfer between eyes')
    fit = _model(view,donor['scale'] if donor_scale else 1.)
    projected,ok = op.project(donor['points'],fit['yaw'],donor['height'])
    pixels = op._pixels(fit,projected)
    local = pixels-view['lo']-.5
    coords = local[:,::-1].T
    footprint = map_coordinates(view['valid'].astype(float),coords,order=1,mode='constant')
    eligible = np.flatnonzero(ok & (footprint>.999999))
    # One observation per actual output pixel. Keep the nearest projected
    # sample, leaving the other unobserved parts of the iris untouched.
    cells = np.floor(pixels[eligible]).astype(int)
    distance = np.linalg.norm(pixels[eligible]-cells-.5,axis=1)
    order = np.argsort(distance,kind='stable')
    _,unique = np.unique(cells[order],axis=0,return_index=True)
    indices = eligible[order[unique]]
    summary = _residual(fit,view)
    summary.update(source=donor['source'],target=view['row']['index'],donor_scale=bool(donor_scale),
                   model_scale=donor['scale'] if donor_scale else 1.,independent=view['row']['index']!=donor['source'],
                   rays=len(projected),supported=len(eligible),unique_pixels=len(indices),sectors=0,folds=[])
    if len(indices):
        rgb = np.stack([map_coordinates(c,coords[:,indices],order=1,output=float)
                        for c in np.moveaxis(view['rgb'],-1,0)],axis=1)
        difference = np.abs(rgb-donor['rgb'][indices])/255.
        directions = donor['points'][indices]
        sector = np.floor(np.arctan2(directions[:,1],directions[:,0])*6./np.pi).astype(int)%12
        summary['sectors'] = int(len(np.unique(sector)))
        for i in (0,1):
            part = difference[sector%2==i]
            row = dict(samples=len(part))
            if len(part)>=12:
                row.update(median_rgb=np.median(part,axis=0).tolist(),p90_rgb=np.quantile(part,.90,axis=0).tolist())
            summary['folds'].append(row)
    summary['colour_supported'] = bool(len(indices)>=24 and summary['sectors']>=4 and
                                        all('p90_rgb' in f for f in summary['folds']))
    return dict(indices=indices,pixels=pixels[indices],rgb=donor['rgb'][indices],
                depth=donor['height'][indices],report=summary)
