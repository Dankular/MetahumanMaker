"""Repeated optical measurements in original sensor pixels, one eye at a time."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

if __package__:
    from . import portrait_optics as op
else:
    import portrait_optics as op


def _pair(images):
    a = np.asarray(images)
    if a.ndim!=4 or a.shape[0]!=2 or a.shape[3]!=3 or a.dtype!=np.uint8:
        raise ValueError('Two independent, unresized RGB8 captures are required')
    return a


def _region(a,b,region):
    mask = np.asarray(region)
    if mask.dtype!=bool or mask.shape!=a.shape[1:3] or a.shape!=b.shape:
        raise ValueError('Expected one registered aperture')
    return mask


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x,dtype=float))))


def paired(before, after, region):
    """Bounds from all four cross-exposure differences and both repeat pairs."""
    a,b = _pair(before),_pair(after)
    mask = _region(a,b,region)
    n = int(mask.sum())
    if n<24:
        return dict(status='insufficient',samples=n)
    x,y = (v[:,mask].astype(np.float32) for v in (a,b))
    control,repeat = (_rms(v[0]-v[1]) for v in (x,y))
    scores = [_rms(p-q) for p in x for q in y]
    bound = 1.3*max(control,repeat)+.5
    status = 'changed' if min(scores)>bound else 'within_noise' if max(scores)<=bound else 'ambiguous'
    stable = np.maximum(y.min(0)-x.max(0),x.min(0)-y.max(0)).max(1)
    return dict(status=status,samples=n,control=control,repeat=repeat,threshold=bound,
                lower=min(scores),upper=max(scores),stable_px=int((stable>3.).sum()),
                delta_rgb=(y.mean((0,1))-x.mean((0,1))).tolist())


def motion(before, after):
    """Compare two pairs of localized features with geometric displacement.

    An uncertain point is never replaced by its predicted position. A small
    repeat error alone does not establish a subpixel geometric fit.
    """
    if len(before)!=2 or len(after)!=2:
        raise ValueError('Missing repeat')
    rows = [*before,*after]
    if any(v.get('status')!='resolved' for v in rows):
        return dict(status='unresolved')
    xy,pred = (np.array([v[k] for v in rows],float) for k in ('pixel','predicted_px'))
    spread = np.array([v['spread_px'] for v in rows],float)
    if (xy.shape!=pred.shape or xy.shape!=(4,2) or not np.isfinite([xy,pred]).all()
            or not np.isfinite(spread).all() or spread.min()<0.
            or np.max(np.linalg.norm(pred[::2]-pred[1::2],axis=1))>.01):
        raise ValueError('Unmatched optical station')
    repeat = float(np.linalg.norm(xy[::2]-xy[1::2],axis=1).max())
    delta = xy[2:].mean(0)-xy[:2].mean(0)
    expected = pred[2]-pred[0]
    error = float(np.linalg.norm(expected-delta))
    bound = max(.5,1.3*repeat,float(spread.max()))
    status = 'moved' if np.linalg.norm(delta)>bound else 'within_noise'
    return dict(status=status,delta_px=delta.tolist(),expected_px=expected.tolist(),error_px=error,
                repeat_px=repeat,threshold_px=bound,within_half_pixel=bool(bound<=.5 and error<=.5))


def wet_edge(active, dry, region, lower):
    """Find a narrow, repeated ridge and test whether removing the film suppresses it.

    lower is the predicted screen y of the lower lid in the local patch,
    indexed by x with pixel centres at y+.5. Multiple ridges get separate
    counts. A bright line that survives film removal is not assigned to it.
    """
    a,b = _pair(active),_pair(dry)
    mask = _region(a,b,region)
    edge = np.asarray(lower,float)
    if edge.shape!=(mask.shape[1],) or not np.isfinite(edge).all():
        raise ValueError('Missing registered lower lid')
    x,y = (v@op.LUMA for v in (a,b))
    def ridge(image):
        z = gaussian_filter(image,(0,.6,.65))
        p = z[:,2:-2]-np.maximum(z[:,:-4],z[:,4:])
        return np.pad(p,((0,0),(2,2),(0,0)))
    peak = ridge(x)
    common = mask&(peak.min(0)>5.)&(x.min(0)>90.)
    def support(eligible):
        # Reject isolated bright pixels, including single-frame sparkle.
        around = np.pad(eligible,1)
        neighbors = np.logical_or.reduce([around[j:j+eligible.shape[0],k:k+eligible.shape[1]]
                                          for j in (0,1,2) for k in (0,2)])
        return eligible&neighbors
    common = support(common)
    exposed = support(common&(peak.min(0)-ridge(y).max(0)>3.))
    def stats(hits):
        rows,cols = np.nonzero(hits)
        width = int(hits.any(0).sum())
        multiple = sum(bool(np.any(np.diff(np.flatnonzero(hits[:,i]))>=3)) for i in np.unique(cols))
        d = rows+.5-edge[cols]
        return dict(columns=width,doubled=multiple,offset_px=float(np.median(d)) if width else None,
                    abs_p90_px=float(np.quantile(abs(d),.9)) if width else None)
    active_stats,film = stats(common),stats(exposed)
    single = mask[None,:,:]&(peak>5.)&(x>90.)
    union = int(single.any(0).sum())
    shimmer = float(np.logical_xor(*single).sum()/union) if union else None
    return dict(status='isolated' if film['columns']>=6 else 'unresolved',
                visible=active_stats,film=film,repeat_disagreement=shimmer,pixels=paired(a,b,mask))


def transfer(before, after, source, target):
    """Compare observed fibres with a once-refracted and a planar transfer.

    Both paths sample exactly the same supported iris coordinates. Neither
    path uses a feature fit from the target image. Camera bases are in the
    posed eye frame. Origin and pitch are pixel centres and pixels per mm.
    """
    a,b = _pair(before),_pair(after)
    # Exclude the pupil and limbal transition. The twelve sectors are split
    # before image lookup so that sparse unilateral evidence stays visible.
    t,r = np.meshgrid((np.arange(240)+.5)*np.pi/120.,np.linspace(.40,.81,26)*op.IRIS)
    xy = np.stack((r*np.cos(t),r*np.sin(t)),axis=-1).reshape(-1,2)
    sectors = (t.ravel()/(np.pi/6.)).astype(int)
    valid = np.ones(len(xy),bool)
    measurements = []
    for pair,view in ((a,source),(b,target)):
        pose = op.frame(view['camera_basis'])
        center = np.asarray(view['origin'],float)
        pitch = float(view['pitch'])
        mask = np.asarray(view['valid'])
        if (center.shape!=(2,) or not np.isfinite(center).all() or not .1<pitch<100.
                or mask.dtype!=bool or mask.shape!=pair.shape[1:3]):
            raise ValueError('Invalid registered cornea')
        bent,seen = op.project(xy,pose)
        inverse,ok,_,_ = op.trace(bent,pose)
        valid &= seen&ok&(np.linalg.norm(inverse-xy,axis=1)<1.e-5)
        flat = xy@pose[:2,:2].T+(op.CORNEA-op.DEPTH)*pose[:2,2]
        y = pair@op.LUMA
        hi = gaussian_filter(y,(0,.65,.65))-gaussian_filter(y,(0,2.,2.))
        samples = []
        for points in (bent,flat):
            coords = (center+pitch*points-.5)[:,::-1].T
            valid &= map_coordinates(mask.astype(float),coords,order=1)>.999
            for plane in y:
                light = map_coordinates(plane,coords,order=1)
                valid &= (light>8.)&(light<128.)
            samples.append(np.stack([map_coordinates(image,coords,order=1) for image in hi]))
        measurements.append(samples)
    report = {}
    for fold in (0,1):
        use = valid&((sectors%2)==fold)
        count = len(np.unique(sectors[use]))
        row = report[str(fold)] = dict(samples=int(use.sum()),sectors=count,status='insufficient')
        if count<3 or use.sum()<120:
            continue
        def corr(v,w):
            p,q = (z[use]-z[use].mean() for z in (v,w))
            return float((p@q)/max(1.e-8,np.linalg.norm(p)*np.linalg.norm(q)))
        for name,(first,second) in zip(('bent','planar'),zip(*measurements),strict=True):
            cross = [corr(p,q) for p in first for q in second]
            row[name] = dict(lower=min(cross),upper=max(cross),repeat=min(corr(*first),corr(*second)))
        if min(row['bent']['repeat'],row['planar']['repeat'])<.5:
            row['status'] = 'unstable'
        elif row['bent']['lower']>max(.25,row['planar']['upper']+.04):
            row['status'] = 'refracted'
        elif row['planar']['lower']>max(.25,row['bent']['upper']+.04):
            row['status'] = 'planar'
        else:
            row['status'] = 'unresolved'
    return report
