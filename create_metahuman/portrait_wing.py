"""Fit the unsupported outer end of an existing signed eyeliner field.

The original pose, photograph and registered neutral texture remain separate.
Only scalar gate-space widths, heights and pigment levels enter the fit.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import distance_transform_edt


_STATIONS = ('104','110','115','119','122')


def _anchor(record, side):
    down = np.array(record['down'],float)
    center = np.array(record['canthus_midpoint'],float)
    width = float(record['width_px'])
    if (side not in ('L','R') or record.get('status')!='measured'
            or center.shape!=(2,) or not np.isfinite(center).all() or down.shape!=(2,)
            or not np.isclose(down@down,1.,atol=.0002) or not 80.<=width<=1200.):
        raise ValueError('Missing registered eye chord')
    return center,down,down[::-1]*([1.,-1.] if side=='L' else [-1.,1.]),width


def plan(record, side, reference, control, calibration, release):
    """Derive a tapered screen-space correction from repeated wing measurements.

    All arguments except the reference and registration are pairs. A weak
    or occluded tail on the opposite side cannot supply missing stations.
    """
    _,_,_,width = _anchor(record,side)
    if any(len(pair)!=2 for pair in (control,calibration,release)):
        raise ValueError('Need a control, calibration and release pair')
    stations = {}
    for key in _STATIONS:
        rows = [s.get('wing',{}).get(key,{}) for s in (reference,*control,*release,*calibration)]
        if not all(set(row)>={'width_px','height_px','black','skin'} for row in rows):
            raise ValueError('Missing exposed wing station '+key)
        values = np.asarray([[row[k] for k in ('width_px','height_px','black','skin')] for row in rows])
        target,base,control_end = values[0],values[1:5],values[5:]
        if (not np.isfinite(values).all() or (values[:,0]<1.).any() or (values[:,0]>.35*width).any()
                or (np.abs(values[:,1])>.35*width).any() or (values[:,2]<0.).any()
                or (values[:,2]>.5*values[:,3]).any() or (values[:,3]<65).any()
                or (values[:,3]>248).any()):
            raise ValueError('Unsafe wing measurements')
        noise = np.maximum(np.ptp(base,axis=0),np.ptp(control_end,axis=0))
        if np.any(noise[:2]>.015*width) or target[0]-base[:,0].max()<=max(2.,2.*noise[0]):
            raise ValueError('No reliable width deficit at '+key)
        # A large root can include eyelashes. Width may not exceed a small
        # extension of the native root, and must diminish along the tail.
        original,height,black,skin = base[0]
        previous = stations[list(stations)[-1]]['width'] if stations else 1.15*original
        desired = min(previous, .82*target[0]+.18*original, .155*width)
        # A scalar lift can move the middle the wrong way. Follow the
        # independently observed vertical positions, with bounded displacement.
        extent = min(.052*width, max(3.,.75*original+8.))
        center = height+np.clip(.93*(target[1]-height),-extent,extent)
        delta = (target[2]/target[3])**2.2-(black/skin)**2.2
        multiplier = np.clip(1.-1.4*delta,.88,1.)
        stations[key] = dict(width=float(desired),height=float(center),gain=float(multiplier),
            measured_width=float(original),measured_height=float(height),target_width=float(target[0]),
            calibrated_lift=float(control_end[0,1]-height),noise_px=float(max(noise[:2])))
    if not any(abs(v['calibrated_lift'])>max(1.,2.*v['noise_px']) for v in stations.values()):
        raise ValueError('No measured wing response')
    return dict(side=side,width=width,stations=stations,applied=False)


def field(old, neutral, projected, curves, record, proposal):
    """Replace the wing only beyond the outer native lid boundary in UV space.

    projected[y,x] must be the posed, post-offset head projected into the
    recorded gate at this skin texel. Filter out back faces and seams by
    intersecting with the existing pigment footprint and its local margin.
    """
    side = proposal['side']
    center,down,axis,width = _anchor(record,side)
    old,neutral,projected = map(np.asarray,(old,neutral,projected))
    if (proposal['width']!=width or proposal['applied'] or old.shape!=(1024,1024,3)
            or neutral.shape!=old.shape or projected.shape!=(1024,1024,2) or old.max()>.0001
            or neutral.min()<0. or neutral.max()>1.01
            or not all(np.isfinite(v).all() for v in (old,neutral,projected))):
        raise ValueError('Expected native signed wing, neutral RGB and posed skin')
    edge = np.asarray(curves['outer'+side])[:,0]
    sign = 1 if side=='L' else -1
    beyond = sign*(np.arange(1024)+.5)-np.max(sign*edge)
    support = np.min(old,axis=-1)<-.002
    if not 25<=support.sum()<=3000 or not np.any(support[:,beyond>1.]):
        raise ValueError('No native wing')
    y,x = np.where((distance_transform_edt(~support)<12.)&(beyond>1.))
    pos = projected[y,x]-center
    station = .5+(pos@axis)/width
    vertical = -(pos@down)
    if (np.max(np.abs(station-1.))>.75 or np.max(abs(vertical))>.52*width
            or station.min()>1.055 or station.max()<1.25):
        raise ValueError('Wing is not on the projected temple')
    rows = [proposal['stations'][key] for key in _STATIONS]
    params = np.array([[q['width'],q['height'],q['gain']] for q in rows])
    if (not np.isfinite(params).all() or np.any(params[:,0]<=0) or np.any(np.diff(params[:,0])>0)
            or np.any(params[:,0]>.155*width) or np.any(abs(params[:,1])>.35*width)
            or np.any(params[:,2]<.88) or np.any(params[:,2]>1.)):
        raise ValueError('Invalid wing curve')
    span = np.asarray(_STATIONS,float)/100.
    edge_slope = np.clip((params[-1,1]-params[-2,1])/(span[-1]-span[-2]),0.,.42*width)
    tip = np.array([0.,params[-1,1]+.10*edge_slope,params[-1,2]])
    profile = PchipInterpolator(np.r_[span,span[-1]+.10],np.vstack([params,tip]))
    thickness,height,gain = profile(station.clip(span[0],span[-1]+.10)).T

    def smooth(t):
        q = np.clip(t,0.,1.)
        return q*q*(3.-2.*q)

    softness = np.clip(.019*width,3.,8.)
    opacity = smooth(.5+(.5*thickness-abs(vertical-height))/softness)
    opacity *= smooth((span[-1]+.10-station)/.05)
    absorption = np.minimum(neutral[y,x]*[.984,.952,.875],np.maximum(0.,neutral[y,x]-.009))
    desired = -absorption*(opacity*gain)[:,None]
    blend = (smooth((beyond[x]-1.)/6.)*smooth((station-.97)/.09))[:,None]
    result = old.copy()
    result[y,x] += blend*(desired-old[y,x])
    modified = np.max(np.abs(result-old),axis=2)>.0005
    if modified[:,beyond<=1.].any() or not 10<=modified.sum()<=1800:
        raise ValueError('Wing correction overlaps lid margin or exceeds supported area')
    return result, dict(changed_texels=int(modified.sum()),unchanged_root=True,
                        occlusion_extent_px=float(np.max(abs(vertical[modified[y,x]]))),
                        applied=False)
