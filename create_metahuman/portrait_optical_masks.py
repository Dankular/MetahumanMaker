"""Keep corneal reflections distinct from the moving lower meniscus.

Use paired HDR perturbations for causal attribution in the renderer. In a
single photograph only reject contaminated samples. Never identify a lamp,
infer fluid thickness or accept gaze purely from an intensity threshold.
"""
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, label

if __package__:
    from . import portrait_optics as op
else:
    import portrait_optics as op


def isolate(active, point_off, film_off, release, *, iris, margin):
    """Classify reflected point-light components in *linear* luminance.

    Inputs hold repeated samples on a fixed sensor. Two sessions may contribute
    extra baseline and release frames. The smallest signed change against every
    repeat must exceed both the noise floor and the fixed HDR threshold.
    """
    on,off,dry,back = frames = [np.asarray(v) for v in (active,point_off,film_off,release)]
    if (on.ndim!=3 or any(v.ndim!=3 or len(v)<2 or v.shape[1:]!=on.shape[1:]
            or not np.issubdtype(v.dtype,np.floating) or not np.isfinite(v).all() for v in frames)
            or any(np.shape(v)!=on.shape[1:] or np.asarray(v).dtype!=bool for v in (iris,margin))):
        raise ValueError('Require co-registered linear HDR repeats and boolean masks')
    base = np.concatenate((on,back))
    noise = np.maximum(np.ptp(base,axis=0),np.ptp(off,axis=0))
    loss = base.min(0)-off.max(0)
    eligible = iris&(loss>np.maximum(.05,noise*2.))
    ids,count = label(eligible,np.ones((3,3)))
    masks = {k:np.zeros_like(eligible) for k in ('retained','film','ambiguous')}
    rows = []
    for component in range(1,count+1):
        y,x = np.nonzero(ids==component)
        if len(y)<6:
            masks['ambiguous'][y,x] = True
            continue
        coords = np.column_stack((x,y))+.5
        w = loss[y,x].astype(float)
        center = np.average(coords,axis=0,weights=w)
        power = float(w.sum())
        on_pixels,dry_pixels,off_pixels = (v[:,y,x].astype(float) for v in (base,dry,off))
        locs = [np.average(coords,axis=0,weights=v-u) for v in on_pixels for u in off_pixels]
        spread = float(np.linalg.norm(center-locs,axis=1).max())
        wet = on_pixels.min(0)-dry_pixels.max(0)
        dry_noise = np.maximum(noise[y,x],np.ptp(dry_pixels,axis=0))
        supported = wet>np.maximum(.01,dry_noise*2.)
        amount = float(np.maximum(0.,wet[supported]).sum())
        # A strip on the moving film is not another lamp image. Distinguish it
        # only if the independent dry view removes most of the same signal.
        lower = float(w[margin[y,x]].sum()/power)
        if lower>=.65 and amount>=.8*power and spread<=.5:
            kind = 'film'
        elif np.abs(on_pixels[:,None,:]-dry_pixels[None,:,:]).sum(2).max()<=.1*power and spread<=.5:
            kind = 'retained'
        else:
            kind = 'ambiguous'
        masks[kind][y,x] = True
        rows.append(dict(kind=kind,area=len(y),pixel=center.tolist(),point_energy=power,
                         dry_drop=amount,at_margin=lower,spread_px=spread))
    rows.sort(key=lambda q:-q['point_energy'])
    retained = [row for row in rows if row['kind']=='retained']
    single = len(retained)==1 and not any(row['kind']=='ambiguous' for row in rows)
    # Reject all uncertain pixels as well, even a one-pixel highlight.
    return dict(masks=masks,usable=iris&~binary_dilation(eligible),report=dict(
        components=rows,isolated=single,retained=len(retained),discard=int(eligible.sum()),
        film=int(masks['film'].sum()),ambiguous=int(masks['ambiguous'].sum())))


def _pupil(gray,eligible,center,radius,origin):
    # Normalize convolution across missing samples only for the existing
    # centre search. Missing samples cannot supply a valid gradient pair.
    valid = eligible.astype(float)
    smooth = gaussian_filter(gray*valid,.6)/np.maximum(1.e-5,gaussian_filter(valid,.6))
    result = op._pupil(np.where(eligible,gray,smooth),eligible,center-origin,radius)
    if result is None:
        return None
    return dict(result,pixel=(origin+result['pixel']).tolist())


def _guard(witness,tests,radius):
    out = dict(status='insufficient',candidates=tests)
    if (witness.get('status')!='resolved' or witness.get('external_only')
            or witness.get('pixel') is None or any(v is None or v['radius_px']<=2.400001 for v in tests)):
        return out
    points = np.array([witness['pixel']]+[v['pixel'] for v in tests])
    if not np.isfinite(points).all():
        raise ValueError('Invalid pupil coordinates')
    spread = max(float(np.max(np.linalg.norm(points[:,None]-points[None,:],axis=2))),
                 *(float(v['spread_px']) for v in [witness,*tests]))
    stable = spread<=max(.75,.055*radius)
    out.update(status='confirmed' if stable else 'inconsistent',spread_px=spread,
               subpixel=bool(stable and spread<=.5 and witness.get('subpixel')))
    if stable:
        # Keep the original measured point. A mask cannot pull the gaze closer
        # to a predicted value or substitute the average of competing points.
        out['pixel'] = list(witness['pixel'])
    return out


def registered_layer(capture, view, height, observed):
    """Trace the donor through the exact sensor model used on output.

    The detector aperture only defines visibility. Its fitted radius and
    centre must not rescale or move the inverse camera. Verify the inverse
    against the physical forward model without using it to infer gaze.
    """
    model = capture._model(view,1.)
    layer = capture.extract(dict(view,fit=model),height,observed)
    if not len(layer['sensor']):
        raise ValueError('Insufficient registered relief')
    local = np.floor(layer['sensor']-view['lo']).astype(int)
    x,y = local.T
    if not np.all(view['valid'][y,x]) or view['glare'][y,x].any():
        raise ValueError('Reflected or occluded ray in donor')
    xy,ok = op.project(layer['points'],model['yaw'],layer['height'])
    error = np.linalg.norm(op._pixels(model,xy)-layer['sensor'],axis=1)
    if not ok.all() or not np.isfinite(error).all() or error.max()>.05:
        raise ValueError('Cannot invert the calibrated camera')
    return layer,dict(count=len(error),max_px=float(error.max()),glare=layer['glare'],
                      occluded=layer['occluded'])


def photo(view):
    """Veto wet-line and bright eyelash fringes before fitting or projection.

    Use a narrow, two-scale ridge test near the measured lower lid. A single
    photograph cannot prove the material generating this edge. Coordinates
    stay in the original sensor frame, including on the returned pupil guard.
    """
    fit = view['fit']
    rgb = np.asarray(view['rgb'])
    xy = np.asarray(view['pixels'])
    valid = np.asarray(view['valid'])
    core = np.asarray(view['cores'])
    radius = float(fit['radius'])
    if (rgb.ndim!=3 or rgb.shape[-1]!=3 or rgb.dtype!=np.uint8 or not np.isfinite(xy).all()
            or xy.shape!=rgb.shape[:2]+(2,) or not np.isfinite(radius) or radius<5.
            or any(v.shape!=rgb.shape[:2] or v.dtype!=bool for v in (valid,core))):
        raise ValueError('Need a registered sensor patch')
    gray = rgb@op.LUMA/255.
    top,low,inside = op._bounds(fit,xy)
    rho = np.linalg.norm(xy-fit['centre'],axis=2)/radius
    aperture = inside&(np.minimum(top,low)>.08)
    lines = inside&(np.abs(low)<.23)&(top>.12)&(rho<1.1)
    for width in (.45,.85):
        image = gaussian_filter(gray,width)
        offset = max(1,int(round(radius*(.07 if width<.6 else .11))))
        ridge = np.zeros_like(gray)
        ridge[offset:-offset] = (image[offset:-offset]-
            np.maximum(image[:-2*offset],image[2*offset:]))
        lines &= (ridge>.035)&(image>.28)
    # An isolated bright cell supplies no evidence for a continuous margin.
    linked = lines&binary_dilation(lines,structure=np.array([[1,0,1]]*3,bool))
    border = binary_dilation(linked,iterations=max(1,int(round(.06*radius))))
    reject = core|border
    candidates = []
    for support in (reject,binary_dilation(reject)):
        candidates.append(_pupil(gray,aperture&~support,fit['centre'],radius,xy[0,0]))
    guard = _guard(view['row'].get('pupil',{}),candidates,radius)
    allowed = valid&aperture&~reject
    return dict(view,valid=allowed,cores=reject,glare=view['glare']|border,
                contact=dict(lower_ridge=int(linked.sum()),removed=int((valid&~allowed).sum()),
                             remaining=int(allowed.sum()),pupil=guard))
