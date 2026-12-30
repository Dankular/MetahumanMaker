"""Primary-camera eye alignment at original sensor resolution.

The same reference chord and scan lines are used on every native exposure.
Visible liner includes both pigment and lashes until a matched on/off trial
isolates their contributions. An exposed limb is a border, not an iris radius.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


def _scanner(rgb, origin, scale, shift, width):
    a = np.asarray(rgb)
    if a.ndim != 3 or a.shape[-1] != 3 or a.dtype != np.uint8:
        raise ValueError("RGB8 sensor required")
    if not .05 <= scale <= 25. or width < 60. or width/scale < 48.:
        raise ValueError("Unresolved sensor")
    half = .92 * width
    lo = np.floor((origin-half-shift)/scale).astype(int)
    hi = np.ceil((origin+half-shift)/scale).astype(int)
    if (lo < 0).any() or (hi > a.shape[1::-1]).any():
        raise ValueError("Eye gate cropped")
    patch = a[lo[1]:hi[1], lo[0]:hi[0]].astype(float)
    # Match the optical sampling bandwidth in gate units before taking gradients.
    sigma = max(1.7, .008 * width) / scale
    y = gaussian_filter(patch @ [.2126, .7152, .0722], sigma)
    red = gaussian_filter(patch[..., 0]-patch[..., 1], sigma)

    def scan(xy, chroma=False):
        axes = (xy-shift)/scale-lo-.5
        if not np.isfinite(axes).all() or (axes < 0).any() or (axes >= hi-lo-1).any():
            raise ValueError("Off-sensor eye sample")
        return map_coordinates(red if chroma else y, np.moveaxis(axes[..., ::-1], -1, 0), order=1)
    return scan


def _pupil(scan, initial, radius):
    """Local positive edge fit. Exclude highlights and demand angular coverage."""
    origin = np.asarray(initial, dtype=float).copy()
    t = np.linspace(0., 2.*np.pi, 96, endpoint=False)
    rays = np.column_stack((np.cos(t), np.sin(t)))
    r = np.arange(.23, 1.66, .015)*radius
    h = max(2, round(1.7/(.015*radius)))
    size = None
    for _ in range(5):
        xy = origin+rays[:, None, :]*r[None, :, None]
        profiles = scan(xy)
        change = profiles[:, 2*h:]-profiles[:, :-2*h]
        best = change.argmax(1)
        index = np.arange(len(best))
        keep = ((change.max(1)>8.) & (best>0) & (best<change.shape[1]-1)
                & (profiles[index,best+2*h]<88.) & (profiles[index,best]<44.))
        if size is not None:
            keep &= np.abs(r[best+h]-size) < max(.19*radius,3.)
        valid = index[keep]
        if len(valid)<32 or np.diff(np.r_[valid,valid[0]+len(t)]).max()>len(t)*.48:
            return dict(status="incomplete pupil", rays=len(valid))
        samples = xy[valid,best[keep]+h]-origin
        # Solve ||p-d||^2 = size^2 relative to the preceding estimate.
        intercept, *delta = np.linalg.lstsq(
            np.column_stack((np.ones(len(samples)),2*samples)),
            np.einsum("ij,ij->i",samples,samples), rcond=None)[0]
        size = float(np.sqrt(max(0.,intercept+np.dot(delta,delta))))
        origin += delta
        if not .32*radius<size<1.6*radius or np.linalg.norm(origin-initial)>.80*radius:
            return dict(status="pupil outside search")
    spread = float(np.quantile(np.abs(np.linalg.norm(samples-delta,axis=1)-size),.8))
    if spread>max(1.6,.18*size):
        return dict(status="inconsistent pupil", rays=len(valid))
    return dict(status="resolved",rays=len(valid),radius_px=size,spread_px=spread,center=origin.tolist())


def _limbus(scan, pupil, radius, sign):
    # Report the visible boundary in the fixed gate. A missing opposite arc
    # cannot be filled with a mirrored bank, especially on the foreshortened eye.
    u,v = np.meshgrid(np.arange(.55,1.22,.005)*radius,np.linspace(-.20,.20,21)*radius)
    xy = pupil+np.stack((sign*u,v),axis=-1)
    profile = scan(xy)
    h = 10
    change = profile[:,2*h:]-profile[:,:-2*h]
    j = change.argmax(1)
    idx = np.arange(len(j))
    valid = ((profile[idx,j+2*h]>63.) & (change.max(1)>28.) & (j>0) & (j<change.shape[1]-1))
    x = xy[idx[valid],j[valid]+h,0]
    if len(x)<13:
        return dict(status="occluded",rays=len(x))
    q = np.quantile(x,[.15,.5,.85])
    return dict(status="resolved" if q[2]-q[0]<.16*radius else "unstable",
                rays=len(x), x_px=float(q[1]), span_px=float(q[2]-q[0]))


def _margins(scan, point, pupil, radius, width):
    """Only sample the sclera outside the registered pupil and limbus.

    The upper liner to sclera transition is dark to light. At the bottom,
    lashes are usually lower than the tissue contact, so locate the change
    from sclera into warm skin separately in red minus green.
    """
    t = np.arange(-1.65,1.25,.008)*radius
    out = {}
    for section in range(19,86,3):
        xy = point(section/100.,t)
        delta = np.min(np.linalg.norm(xy-pupil,axis=1))
        if delta < 1.01*radius:
            continue
        y = scan(xy)
        dy = np.gradient(y,t)
        dc = np.gradient(scan(xy,True),t)
        top = int(np.argmax(np.where((t<-.39*radius)&(t>-1.45*radius),dy,-np.inf)))
        low = int(np.argmax(np.where((t>.04*radius)&(t<.84*radius),dc,-np.inf)))
        inner = y[(t>t[top]+.18*radius)&(t<t[low]-.10*radius)]
        if not len(inner) or float(np.median(inner))<83. or dy[top]<5.:
            continue
        stripe = y[(t>=t[top]-.29*radius)&(t<=t[top]-.06*radius)]
        if len(stripe)<4:
            continue
        values = out[str(section)] = dict(
            top=float(t[top]), strength=float(dy[top]), black=float(np.median(stripe)),
            relative=float(np.median(stripe)/np.median(inner)), sclera=float(np.median(inner)))
        if dc[low]>.90:
            values.update(lower=float(t[low]),gap=float(t[low]-t[top]),
                          gap_width=float((t[low]-t[top])/width))
    return out


def _wing(scan, point, width):
    """Local dark support on the temporal side of the reference canthus."""
    y = np.linspace(-.34,.16,201)
    out = {}
    for position in (104,110,115,119,122):
        values = scan(point(position/100.,y*width))
        skin = float(np.median(values[y>.105]))
        if skin<65. or skin>245.:
            continue
        weight = np.clip((.49-values/skin)/.23,0,1)
        support = weight>.5
        if not support.any() or weight.sum()<2. or support[0] or support[-1]:
            continue
        out[str(position)] = dict(
            width_px=float(weight.sum()*width*(y[1]-y[0])),
            height_px=float(-np.dot(weight,y*width)/weight.sum()),
            black=float(np.median(values[support])),
            skin=skin)
    return out


def measure(rgb, record, side, *, scale=1., shift=(0.,0.)):
    """Use a single measured reference record on both original and rendered pixels.

    Original sensor positions map to the native gate by pixel*scale + shift.
    Keep the default scale and shift on the native frames.
    """
    if side not in ("L","R") or record.get("status")!="measured":
        raise ValueError("Expected registered left or right eye")
    origin = np.asarray(record["canthus_midpoint"],float)
    pupil = np.asarray(record["pupil"]["gate"],float)
    down = np.asarray(record["down"],float)
    width,radius = float(record["width_px"]),float(record["radius_px"])
    shift = np.asarray(shift,float)
    if (any(x.shape!=(2,) or not np.isfinite(x).all() for x in (origin,pupil,down,shift))
            or not np.isclose(down@down,1.,atol=.0002) or not np.isfinite(width)
            or not .09*width<radius<.39*width or radius<18.
            or np.linalg.norm(pupil-origin)>.34*width):
        raise ValueError("Invalid reference gate")
    right = down[::-1]*[1.,-1.]
    outward = right if side=="L" else -right
    def point(position, distance):
        return origin+outward*((position-.5)*width)+np.asarray(distance)[...,None]*down
    scan = _scanner(rgb, origin, scale, shift, width)
    eye = _pupil(scan,pupil,.215*radius)
    edges = {}
    if eye["status"]=="resolved":
        center = np.asarray(eye["center"])
        for key,sign in (("left",-1),("right",1)):
            edges[key] = _limbus(scan,center,radius,sign)
    return dict(pupil=eye,edges=edges,margin=_margins(scan,point,pupil,radius,width),
                wing=_wing(scan,point,width))


def metrics(sample):
    pupil = sample["pupil"]
    values = {}
    if pupil["status"]=="resolved":
        values.update(pupil_x=pupil["center"][0],pupil_y=pupil["center"][1],
                      pupil_radius=pupil["radius_px"])
    for side,edge in sample["edges"].items():
        if edge["status"]=="resolved":
            values["limbus_"+side] = edge["x_px"]
    for key,fields in (("margin",("top","lower","black","gap")),("wing",("width_px","height_px","black"))):
        for position,section in sample[key].items():
            values.update({key+"."+position+"."+k:section[k] for k in fields if k in section})
    return values


def response(reference, before, trial, release, *, scale):
    """Both repeats must improve on every control. Do not mix sides or angles."""
    if not .05<=scale<=25. or any(len(pair)!=2 for pair in (before,trial,release)):
        raise ValueError("Need a reference and three independent exposure pairs")
    samples = [reference,*before,*release,*trial]
    rows = [metrics(i) for i in samples]
    out = {}
    for key,target in rows[0].items():
        if not all(key in r for r in rows):
            out[key] = dict(status="unresolved")
            continue
        control = np.array([r[key] for r in rows[1:5]])
        changed = np.array([r[key] for r in rows[5:]])
        floor = max(1.,.75*scale)
        if key.startswith("pupil"):
            floor = max(floor, samples[0]["pupil"]["spread_px"]+
                        max(i["pupil"]["spread_px"] for i in samples[1:]))
        if key.startswith("limbus"):
            bank = key.split("_")[1]
            floor = max(floor,.5*(samples[0]["edges"][bank]["span_px"]+
                        max(i["edges"][bank]["span_px"] for i in samples[1:])))
        if key.endswith(".black"):
            floor = 4.
        noise = max(float(np.ptp(control)),float(np.ptp(changed)))
        boundary = max(floor,2.*noise)
        base_error = np.abs(control-target)
        field_error = np.abs(changed-target)
        gain = float(base_error.min()-field_error.max())
        loss = float(field_error.min()-base_error.max())
        state = "closer" if gain>boundary else "further" if loss>boundary else "hold"
        out[key] = dict(status=state,target=float(target),before=control.tolist(),after=changed.tolist(),
                        noise=noise,limit=boundary,minimum_gain=gain)
    return out
