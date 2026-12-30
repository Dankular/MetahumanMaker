"""Screen-space eye appearance measurements for a registered portrait.

Samples use original sensor pixels, never resized crops. Coordinates use
image right and down. An observed highlight can include several separate
components. Its centroid is not a pupil or a geometric gaze estimate.
"""
import colorsys

import numpy as np
from scipy.ndimage import gaussian_filter, label, map_coordinates


_Y = np.array([.2126,.7152,.0722])


def _aperture(record):
    down = np.asarray(record['down'],float)
    if down.shape!=(2,) or not np.isclose(down@down,1.,atol=.0002):
        raise ValueError('Invalid eye basis')
    across = down[::-1]*[1.,-1.]
    center = np.asarray(record['iris_center'],float)
    basis = np.stack((across,down))
    radius = float(record['radius_px'])
    if not np.isfinite(radius) or radius<1.:
        raise ValueError('Invalid radius')
    middle = np.asarray(record['canthus_midpoint'])
    offset = .5*record['width_px']*across
    bounds = []
    for arc in ('top','low'):
        track = [record['tracking'][arc+'_'+k] for k in ('left','mid','right')]
        curve = (np.array([middle-offset,*track,middle+offset])-center)@basis.T/radius
        if not np.isfinite(curve).all() or np.min(np.diff(curve[:,0]))<=0.:
            raise ValueError('Invalid lid stations')
        bounds.append(curve.T)
    return center,basis,radius,bounds


def _spots(gray,xy,mask,radius):
    if mask.sum()<16:
        return []
    floor = float(np.median(gray[mask]))
    local = gaussian_filter(gray,max(.9,.22*radius))
    candidate = mask&(gray>max(90.,floor+44.))&(gray-local>22.)
    regions,n = label(candidate,np.ones((3,3),bool))
    spots = []
    for i in range(1,n+1):
        select = regions==i
        intensity = gray[select]
        peak = float(intensity.max())
        area = len(intensity)
        if area<2 or area>.13*np.pi*radius**2 or peak<max(floor+60.,128.):
            continue
        excess = intensity-floor
        weight = excess/excess.sum()
        points = xy[select]
        center = weight@points
        dx = (points-center)*radius
        cov = (dx.T*weight)@dx+np.eye(2)/12.
        values,axes = np.linalg.eigh(cov)
        minor,major = np.sqrt(values)*4.
        spots.append(dict(area=area,core=int((intensity>=(peak+floor)*.5).sum()),
            peak=peak,clipped=int((intensity>=254.).sum()),excess=float(excess.sum()),
            center_r=center.tolist(),major_r=float(major/radius),minor_r=float(minor/radius),
            angle_deg=float(np.degrees(np.arctan2(*axes[::-1,1]))%180.),aspect=float(major/minor),
            fraction=float(area/(np.pi*radius**2))))
    return sorted(spots,key=lambda item:-item['excess'])


def _limbus(gray,visible,origin,basis,radius):
    """Measure exposed left/right dark-to-light edges independently."""
    data = {}
    smoothed = gaussian_filter(gray,max(.55,.025*radius))
    r = np.linspace(.59,1.33,91)
    for name,sign in [('left',-1),('right',1)]:
        slopes = np.linspace(-.32,.32,17)
        rays = np.column_stack((sign*np.cos(slopes),np.sin(slopes)))@basis
        xy = origin+rays[:,None,:]*(r[None,:,None]*radius)
        coords = xy[...,::-1].transpose(2,0,1)
        a = map_coordinates(smoothed,coords,order=1)
        good = map_coordinates(visible.astype(float),coords,order=1)>.95
        w = max(3,round(1./(radius*(r[1]-r[0]))))
        delta = a[:,2*w:]-a[:,:-2*w]
        delta[~(good[:,2*w:]&good[:,:-2*w])]=0.
        j = np.argmax(delta,axis=1)
        accepted = (delta.max(axis=1)>18.)&(j>1)&(j<delta.shape[1]-2)
        values = r[j[accepted]+w]
        row = data[name] = dict(rays=len(values))
        if len(values)>=6:
            center = float(np.median(values))
            span = float(np.quantile(np.abs(values-center),.8))
            row.update(arc_r=center,spread_r=span,resolved=bool(span<=.11 and radius>=16.))
    return data


def measure(rgb,record,*,shift=(0.,0.)):
    """Sample iris, sclera, lid gradient and glints in an existing eye registration.

    Record coordinates are on the matched gate. The original sensor maps
    to that gate as sensor * record['sensor_scale'] + shift.
    """
    if record.get('status')!='measured':
        return dict(status='no_registration')
    center,basis,gate_radius,bounds = _aperture(record)
    scale = float(record['sensor_scale'])
    if not .05<=scale<=25.:
        raise ValueError('Invalid camera scale')
    sensor = (center-np.asarray(shift,float))/scale
    radius = gate_radius/scale
    if radius<8.:
        return dict(status='resolution_limit')
    if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:
        raise ValueError('Expected an RGB8 photograph')
    x0,y0 = np.floor(sensor-2.25*radius).astype(int).clip(0)
    x1,y1 = np.ceil(sensor+2.25*radius).astype(int).clip(0)
    patch = rgb[y0:y1,x0:x1].astype(float)
    if not patch.size:
        raise ValueError('No matching eye pixels')
    y,x = np.indices(patch.shape[:2])
    xy = (np.stack((x+x0+.5,y+y0+.5),axis=-1)-sensor)/radius
    u,v = np.moveaxis(xy@basis.T,-1,0)
    top,low = (np.interp(u,*curve) for curve in bounds)
    position = (v-top)/np.maximum(.05,low-top)
    valid = (u>bounds[0][0,0])&(u<bounds[0][0,-1])
    valid &= ((v-top)>.055)&((low-v)>.055)
    r = np.hypot(u,v)
    gray = patch@_Y
    spots = _spots(gray,xy,valid&(r<.88),radius)
    edges = _limbus(gray,valid,sensor-[x0+.5,y0+.5],basis,radius)
    for edge in edges.values():
        if 'arc_r' in edge:
            edge['gate_px'] = edge['arc_r']*gate_radius
    clean = valid&(position>.07)&(position<.92)&(gray>9.)&(gray<238.)
    for spot in spots:
        reach = max(1.75/radius,.67*spot['major_r'])
        clean &= np.linalg.norm(xy-spot['center_r'],axis=-1)>reach
    iris = clean&(r>.48)&(r<.8)
    white = clean&(r>1.16)&(r<1.8)
    mid = (position>.38)&(position<.70)
    upper = (position>.10)&(position<.27)
    def read(gate):
        count = int(gate.sum())
        if count<12:
            return dict(count=count)
        color = np.median(patch[gate],axis=0)
        return dict(count=count,rgb=color.tolist(),level=float(color@_Y))
    bands = {'iris':read(iris&mid),'sclera':read(white&mid),
             'iris_upper':read(iris&upper),'sclera_upper':read(white&upper)}
    for key in ('iris','sclera'):
        if 'level' in bands[key] and 'level' in bands[key+'_upper']:
            bands[key]['upper_ratio'] = bands[key+'_upper']['level']/max(1.,bands[key]['level'])
    if all('rgb' in bands[k] for k in ('iris','sclera')):
        relative = np.array(bands['iris']['rgb'])/np.maximum(bands['sclera']['rgb'],1.)
        hue,sat,_ = colorsys.rgb_to_hsv(*relative)
        bands['iris'].update(saturation=float(sat),hue_deg=float(360*hue) if sat>.075 else None,
            sclera_ratio=bands['iris']['level']/max(1.,bands['sclera']['level']))
    trusted = record.get('iris',{}).get('valid',False) and radius>=14.
    return dict(status='measured',sensor_radius=radius,gate_radius=gate_radius,
                reliable_color=bool(trusted),bands=bands,edges=edges,spots=spots)


def compact(sample):
    """Keep distinct compact highlights, rejecting elongated lid or scleral edges."""
    return [s for s in sample.get('spots',[]) if s['aspect']<=3. and s['area']>=3
            and np.linalg.norm(s['center_r'])+.3*s['major_r']<.90]


def values(sample):
    """Scalar observations in display levels, normalized areas and iris radii."""
    out = {}
    for band,row in sample.get('bands',{}).items():
        for key in ('level','upper_ratio','saturation','sclera_ratio'):
            if key in row:
                out[band+'.'+key] = row[key]
    peaks = compact(sample)
    if peaks:
        strongest = max(peaks,key=lambda x:x['peak'])
        out.update(glints=len(peaks),peak=strongest['peak'],fraction=strongest['fraction'],
                   clipped=sum(q['clipped'] for q in peaks),aspect=strongest['aspect'])
    return out


def proposal(samples,catalogue,lamp):
    """Return small independent one-variable trials. Never infer gaze from a glint.

    The centre-band iris colour is relative to the adjacent sclera in
    each view. Shared settings move only when both sides support the
    same direction. Saturation and value responses need separate
    perturbations before any recommendation can be accepted.
    """
    eyes = {}
    for side,slot in [('L','3'),('R','4')]:
        fields = catalogue[slot]
        data = [samples[k][side] for k in ('reference','control','repeat')]
        ref,before,repeat = map(values,data)
        row = eyes[side] = dict(target=ref,control=before,tests={},holds=[])
        if fields['switches'].get('Is Right Eye')!=(side=='R'):
            row['holds'].append('static handedness unconfirmed, use registered eye slots')
        params = fields['scalars']
        def trial(key,ratio,limit,bounds):
            old = (lamp or {}).get('radius') if key=='eye radius' else params.get(key)
            if old is None or not bounds[0]<=old<=bounds[1]:
                row['holds'].append('missing or unsafe '+key)
                return
            step = float(np.clip(old*(ratio-1.),-limit,limit))
            new = float(np.clip(old+step,*bounds))
            if abs(old-new)>.0005:
                row['tests'][key] = dict(old=float(old),value=round(new,5))
        def gap(key,threshold):
            if not all(key in x for x in (ref,before,repeat)):
                return False
            return abs(ref[key]-before[key])>max(threshold,3*abs(before[key]-repeat[key]))
        if all(r.get('reliable_color') for r in data):
            if gap('iris.saturation',.025) and before['iris.saturation']>.1:
                trial('Iris Global Saturation',1.+.65*(ref['iris.saturation']/before['iris.saturation']-1.),
                      .08,(.45,1.85))
            if gap('iris.sclera_ratio',.018) and before['iris.sclera_ratio']>.06:
                trial('Iris Primary Color Value',1.+.5*(ref['iris.sclera_ratio']/before['iris.sclera_ratio']-1.),
                      .06,(.16,1.))
            if gap('sclera.upper_ratio',.04):
                row['holds'].append('measure occlusion separately from overall scleral brightness')
        else:
            row['holds'].append('iris colour obscured or undersampled')
        if ref.get('glints',0)>1:
            row['holds'].append('multiple highlights cannot identify a single lamp position')
        if (gap('fraction',.0005) and ref['fraction']>before['fraction'] and before['glints']==repeat['glints']==1
                and min(q.get('sensor_radius',0.) for q in data)>=14.):
            trial('eye radius',np.sqrt(ref['fraction']/before['fraction']),.6,(.35,3.))
            if gap('peak',10.) and before['peak']>ref['peak']:
                trial('Cornea Roughness',(ref['fraction']/before['fraction'])**.25,.01,(.025,.25))
        if not fields['switches'].get('Use Fake Cube Reflection'):
            row['holds'].append('fake reflection switch is off')
    shared = {}
    for key in sorted(eyes['L']['tests'].keys()&eyes['R']['tests'].keys()):
        left,right = [eyes[k]['tests'][key] for k in 'LR']
        delta = [p['value']-p['old'] for p in (left,right)]
        if abs(left['old']-right['old'])<1.e-5 and delta[0]*delta[1]>0.:
            shared[key] = round(left['old']+min(delta,key=abs),5)
    return dict(eyes=eyes,individual_trials=[{k:v} for k,v in shared.items()],applied=False)


def response(reference,control,test,release):
    """Compare disjoint repeated exposures against both original and restored controls."""
    if min(map(len,(control,test,release)))<2:
        raise ValueError('Two independent shots per setting are required')
    ref = values(reference)
    base = [values(row) for row in control+release]
    changed = [values(row) for row in test]
    result = {}
    for key in sorted(set(ref).intersection(*base,*changed)):
        a = np.array([r[key] for r in base])
        b = np.array([r[key] for r in changed])
        if not np.isfinite(np.r_[a,b,ref[key]]).all():
            raise ValueError('Nonfinite response')
        threshold = dict(peak=1.,clipped=0.,glints=0.,aspect=.02,fraction=.00005)
        noise = max(float(np.ptp(a)),float(np.ptp(b)),threshold.get(key,1. if key.endswith('.level') else .002))
        old,new = np.abs(a-ref[key]),np.abs(b-ref[key])
        better = old.min()-new.max()>noise
        worse = new.min()-old.max()>noise
        result[key] = dict(target=ref[key],base=[float(a.min()),float(a.max())],
                           trial=[float(b.min()),float(b.max())],noise=noise,
                           status='closer' if better else 'further' if worse else 'hold')
    return result
