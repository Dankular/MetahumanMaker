"""Independent per-eye response tests on paired linear HDR sensor exposures.

Call normal_response at each lighting position with the registered masks.
Call reflection_arc under a moving point source. These tests read arrays
in native sensor coordinates without image warping or raster resizing.
"""
import math
import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter, label


def _exposures(value, gate):
    array=np.asarray(value)
    if (array.dtype.kind!='f' or array.ndim!=4 or array.shape[0]!=2 or array.shape[-1]!=3
            or not np.isfinite(array).all() or array.shape[2]>1536):
        raise ValueError('Two finite floating point linear RGB frames required')
    if any(mask.dtype!=bool or mask.shape!=array.shape[1:3]
           for mask in (gate['iris'],gate['fibres'],gate['sclera'])):
        raise ValueError('Incompatible aperture')
    if np.any(gate['iris']&gate['sclera']) or np.any(gate['fibres']&~gate['iris']):
        raise ValueError('Overlapping iris, sclera or incorrect fibre mask')
    return array


def _measure(before,after,release,mask):
    """Local sign held out by sample, with a second active-light return.

    Restrict the comparison to physically projected areas. A weak response
    or a small patch is not evidence that an entire material switch works.
    """
    a,b = (values[:,mask].astype('f4') for values in (before,after))
    z = release[:,mask].astype('f4') if release is not None else None
    y,x = np.nonzero(mask)
    if len(x)<100:
        return dict(status='insufficient',samples=len(x))
    rms = lambda t:float(np.sqrt(np.mean(np.square(t,dtype=float))))
    scale = max(1.e-6,float(np.median(np.linalg.norm(a,axis=2))))
    base = np.concatenate((a,z)) if z is not None else a
    bound = max(rms(p-q) for p in base for q in base)
    repeat = rms(b[0]-b[1])
    signal = min(rms(p-q) for p in base for q in b)
    limit = 1.3*max(bound,repeat)+1.e-4*scale
    checks = []
    for i,j in ([(0,1),(1,0)] if z is not None else []):
        learn = a[i]-b[i]
        amplitude = np.linalg.norm(learn,axis=1)
        floor = max(.001*scale,float(np.quantile(np.linalg.norm(a[i]-z[i],axis=1),.98)))
        selected = amplitude>floor
        record = dict(candidates=int(selected.sum()),status='insufficient',floor=floor)
        checks.append(record)
        if selected.sum()<24:
            continue
        normal = learn[selected]/amplitude[selected,None]
        def signed(delta):
            return (delta[selected]*normal).sum(1)
        value = np.minimum(signed(a[j]-b[j]),signed(z[j]-b[j]))
        null = signed(a[j]-z[j])
        threshold = max(.001*scale,2.5*rms(null))
        ok = value>threshold
        tiles = (y[selected][ok]//12)*128+x[selected][ok]//12
        support = len(np.unique(tiles))
        record.update(tiles=support,heldout=int(ok.sum()),fraction=float(ok.mean()),threshold=threshold,
            status='detected' if ok.sum()>24 and support>=5 and ok.mean()>.20 else 'hold')
    status = 'broad' if signal>limit else 'local' if checks and all(
        row['status']=='detected' for row in checks) else 'hold'
    return dict(status=status,samples=len(x),scale=scale,signal=signal,bound=bound,
                repeat=repeat,threshold=limit,relative_rms=signal/scale,partitions=checks)


def _luma(values):
    return values @ np.array([.2126,.7152,.0722],dtype='f4')


def _high(values):
    # Resolve short spatial wavelengths separately from the smooth iris bowl.
    y = _luma(values)
    return (y-gaussian_filter(y,(0.,1.7,1.7)))[...,None]


def _spots(frame,gate):
    luma = _luma(frame)
    region = gate['iris']
    # The HDR macro sensors use separate, non-clipped linear measurements.
    # Use the same threshold for all exposures and both eyes.
    image,n = label((luma>1.3)&region,np.ones((3,3)))
    glints = []
    for i in range(1,n+1):
        y,x = np.nonzero(image==i)
        if len(y)<6:
            continue
        weight = luma[y,x].astype(float)-1.3
        center = np.average(np.stack((x,y),axis=1)+.5,axis=0,weights=weight)
        glints.append(dict(area=len(y),pixel=center.tolist(),energy=float(weight.sum())))
    return sorted(glints,key=lambda x:-x['energy'])


def _glints(samples):
    base = samples[0]
    if not base or any(len(row)!=len(base) for row in samples):
        return dict(status='unresolved',counts=[len(row) for row in samples])
    spread = []
    for row in samples[1:]:
        pending = list(row)
        for item in base:
            delta = [math.dist(item['pixel'],candidate['pixel']) for candidate in pending]
            i = int(np.argmin(delta))
            spread.append(delta[i])
            pending.pop(i)
    maximum = max(spread)
    return dict(status='stable' if maximum<=.5 else 'shifted',count=len(base),initial=base,max_delta_px=maximum)


def normal_response(gate, *, fitted, native, zero, restored):
    """Isolate the fitted normal from the stock texture and zero strength."""
    current,stock,flat,returned = [_exposures(v,gate) for v in (fitted,native,zero,restored)]
    groups = (current,stock,flat,returned)
    highlights = _glints([_spots(frame,gate) for pair in groups for frame in pair])
    # Keep bright reflections and edges out of the texture witness. The same
    # eroded gate is used for all eight frames, including both null pairs.
    mask = gate['fibres'].copy()
    for pair in groups:
        mask &= np.all((_luma(pair)<.95)&(_luma(pair)>.003),axis=0)
    mask = binary_erosion(mask,iterations=6)
    control_h,return_h = _high(current),_high(returned)
    tests = {}
    for key,other in [('stock',stock),('zero',flat)]:
        checks = dict(iris=_measure(current,other,returned,gate['iris']),
                      fibres=_measure(current,other,returned,mask),
                      highpass=_measure(control_h,_high(other),return_h,mask),
                      sclera=_measure(current,other,returned,gate['sclera']))
        # A visible glint or an overall iris tone shift cannot confirm the
        # spatial response of the fitted map. Require short-band support.
        checks['isolated'] = (checks['highpass']['status'] in ('local','broad') and
             checks['fibres']['status'] in ('local','broad') and checks['sclera']['status']=='hold')
        tests[key] = checks
    return dict(controls=tests,glints=highlights,
        status='isolated' if highlights['status']=='stable' and all(v['isolated'] for v in tests.values())
               else 'held')


def _trajectory(points,expected,energies):
    p = np.asarray(points,dtype=float)
    if p.shape!=(5,2,2) or expected.shape!=(5,2) or not np.isfinite(p).all():
        raise ValueError('Need two independent glint observations at five stations')
    repeat = np.linalg.norm(p[:,0]-p[:,1],axis=1)
    expected_step = np.diff(expected,axis=0)
    nominal = np.linalg.norm(expected_step,axis=1)
    if not np.all(nominal>1.):
        raise ValueError('Insufficient incident direction change')
    tracks = []
    for j in (0,1):
        # Two interior positions are held out of the endpoint prediction.
        # Test each repeat in isolation. Never average the two eyes or repeats.
        line = p[:,j]
        delta = np.diff(line,axis=0)
        span = np.linalg.norm(delta,axis=1)
        cosine = np.sum(delta*expected_step,axis=1)/(np.maximum(span,1.e-6)*nominal)
        held = np.linalg.norm(line[[1,3]]-.5*(line[[0,2]]+line[[2,4]]),axis=1)
        measured = line-line[2]
        miss = np.linalg.norm(measured-(expected-expected[2]),axis=1)
        energy = np.asarray(energies,dtype=float)[:,j]
        step = np.abs(np.diff(energy))/np.maximum(np.maximum(energy[:-1],energy[1:]),1.e-6)
        ok = (cosine.min()>.90 and span.min()>2. and held.max()<=1.5 and step.max()<.35)
        tracks.append(dict(smooth=bool(ok),position_px=line.tolist(),step_px=span.tolist(),
            direction_cosine=cosine.tolist(),heldout_error_px=held.tolist(),
            maximum_relative_energy_step=float(step.max()),sphere_delta_error_px=miss.tolist(),
            within_half_pixel_of_sphere=bool(miss.max()<=.5)))
    status = 'smooth' if all(t['smooth'] for t in tracks) and repeat.max()<=.5 else 'held'
    return dict(status=status,repeat_px=repeat.tolist(),tracks=tracks)


def reflection_arc(gate, offsets_cm, pairs, expected):
    """Track one corneal spot at five ordered lamp positions and test both repeats."""
    expected=np.asarray(expected,dtype=float)
    offsets_cm=np.asarray(offsets_cm,dtype=float)
    if (expected.shape!=(5,2) or not np.isfinite(expected).all() or len(pairs)!=5
            or offsets_cm.shape!=(5,) or not np.isfinite(offsets_cm).all()
            or np.any(np.diff(offsets_cm)<=0) or not np.allclose(np.diff(offsets_cm),offsets_cm[1]-offsets_cm[0])
            or not math.isfinite(gate['radius']) or gate['radius']<=0.):
        raise ValueError('Need a registered five-position uniform light sweep')
    centers,energy,observations = [],[],[]
    for i,position in enumerate(expected):
        row = dict(offset_cm=float(offsets_cm[i]),expected_px=position.tolist(),frames=[])
        observations.append(row)
        for shot in _exposures(pairs[i],gate):
            candidates = _spots(shot,gate)
            distance = [math.dist(spot['pixel'],position) for spot in candidates]
            close = [k for k,d in enumerate(distance) if d<.26*gate['radius']]
            # A split nearby reflection is not silently selected by energy.
            row['frames'].append(dict(spots=candidates,distances_px=distance,
                selected=close[0] if len(close)==1 else None))
        if all(frame['selected'] is not None for frame in row['frames']):
            winners = [q['spots'][q['selected']] for q in row['frames']]
            centers.append([q['pixel'] for q in winners])
            energy.append([q['energy'] for q in winners])
    trajectory = (_trajectory(centers,expected,energy) if len(centers)==len(offsets_cm)
                  else dict(status='unresolved',stations=len(centers)))
    return dict(observations=observations,trajectory=trajectory,radius_px=gate['radius'])
