"""Paired strand observations on the actual fitted surface. All geometry is in Unreal centimetres."""

import math


REGIONS = tuple(side+"_"+zone for side in "LR" for zone in ("cheek","jaw","ear"))


def _check(test, reason):
    if not test:
        raise ValueError(reason)


def orbit(anchors, yaw, *, distance=90., span=26., pitch=0.):
    """Frame in head space using bilateral eye and ear anchors, with fixed lens for a dolly."""
    import numpy as np
    lv, rv, le, re = (np.asarray(anchors['FACIAL_'+k][:3], float)
                      for k in ('L_Eye','R_Eye','L_Ear','R_Ear'))
    base = lv - rv
    width = np.linalg.norm(base)
    _check(3 < width < 10 and 6 < np.linalg.norm(le-re) < 25
           and -85<=yaw<=85 and -30<=pitch<=30 and 30<=distance<=800 and 10<=span<=220,
           'Invalid face, distance, angle or gate')
    center = (lv+rv)*.5
    x = base/width
    z = np.cross(x,center-(le+re)*.5)
    _check(np.linalg.norm(z)>3., 'Incoherent ear locations')
    z /= np.linalg.norm(z)
    # An ear can lie below the eyes. Use the actual actor up direction for roll.
    up = np.array([0.,0.,1.])
    up -= (up@x)*x
    _check(z@up>.5,'Unsupported head tilt or axis order')
    z = up/np.linalg.norm(up)
    y = np.cross(z,x)
    v = math.radians(yaw)
    w = math.radians(pitch)
    right = math.cos(v)*x - math.sin(v)*y
    front = math.sin(v)*x + math.cos(v)*y
    eye = math.cos(w)*front + math.sin(w)*z
    pivot = center-.56*width*y-.66*width*z
    at = pivot+distance*eye
    down = np.cross(eye,right)
    return dict(at=at.tolist(),right=right.tolist(),down=down.tolist(),ahead=(-eye).tolist(),
                focal=1024.*distance/span)


def project(xyz, camera, size):
    import numpy as np
    p = xyz-np.asarray(camera['at'])
    z = p@camera['ahead']
    plane = np.array([camera['right'],camera['down']])
    _check(np.all(z>.05) and np.isfinite(p).all() and size>0, 'Unprojectable hairs')
    return size*(.5 + (p@plane.T)*(camera['focal']/1024./z)[...,None])-.5


def silhouette(points, region, skin, triangles, camera, size):
    """Report each tip on a camera ray clear of the head, not just close to a projected edge."""
    import numpy as np
    import igl
    cast = igl.AABB()
    v = np.ascontiguousarray(skin, float)
    f = np.ascontiguousarray(triangles, dtype=np.int64)
    _check(f.ndim==2 and f.shape[1]==3 and f.min()>=0 and f.max()<len(v)
           and np.isfinite(v).all(), 'Invalid face')
    cast.init(v,f)
    tips = np.ascontiguousarray(points[:,-1], float)
    _check(len(region)==len(tips) and np.isfinite(tips).all() and region.min()>=0 and
           region.max()<len(REGIONS), 'Invalid strand groups')
    rays = np.array(camera['at'])-tips
    rays /= np.linalg.norm(rays,axis=1,keepdims=True)
    pixels = project(tips,camera,size)
    inside = (pixels.min(axis=1)>2)&(pixels.max(axis=1)<size-3)
    seen = (cast.intersect_ray_first(v,f,tips,rays)[0]<0)&inside
    outside = (cast.intersect_ray_first(v,f,tips,-rays)[0]<0)&seen
    return {key:dict(visible=int((seen & (region==i)).sum()),
                     pixels=pixels[outside & (region==i)]) for i,key in enumerate(REGIONS)}

def series(anchors, *, gates=(24,48,54,104,196)):
    """Two obliques expose opposite ear and cheek edges. The panel illuminates each separately."""
    result = {}
    for name,yaw in (('left',-26.),('right',26.)):
        for span in gates:
            camera=orbit(anchors,yaw,distance=span*3.5,span=span,pitch=-8.)
            for label,azimuth in (('side',82.),('back',142.)):
                for sign,edge in ((1,'L'),(-1,'R')):
                    tag=f'{name}_{span}_{edge}_{label}'
                    regions=[edge+'_cheek',edge+'_jaw'] if name==('left' if sign==1 else 'right') else [edge+'_ear']
                    result[tag]=dict(camera=camera,azimuth=sign*azimuth,span=span,edge=edge,
                                     light=label,regions=regions,side=name)
    return result


STATES={'both':(True,True),'stock':(False,True),'added':(True,False),'off':(False,False)}


def describe(unreal, face, extra, stock):
    """Read both groom components, including the stock one when present."""
    _check(extra and extra.groom_asset and extra.binding_asset and
           extra.get_attach_parent()==face and
           extra.binding_asset.target_skeletal_mesh==face.get_editor_property('skeletal_mesh_asset'),
           'Expected an attached and bound strand component')
    result={}
    for key,c in (('added',extra),('stock',stock)):
        if c is None:
            continue
        _check(c.get_owner()==face.get_owner() and isinstance(c,unreal.GroomComponent)
               and c.groom_asset and c!= (stock if key=='added' else extra),
               'Missing, duplicate or unrelated groom')
        result[key]=dict(asset=c.groom_asset.get_name(),component=c.get_name(),visible=c.is_visible(),
                         groups=[row.export_text() for row in c.groom_asset.hair_groups_lod],
                         bias=[float(group.lod_bias) for group in c.groom_groups_desc])
    return result


def display(extra, stock, mode):
    """Change only the active character's vellus components. No asset mutation."""
    _check(mode in STATES and (stock or mode in ('added','off')), 'Unknown isolation state')
    pair=(extra,stock)
    current=[c.is_visible() if c else False for c in pair]
    requested=STATES[mode]
    try:
        for i,c in enumerate(pair):
            if c and current[i]!=requested[i]:
                c.set_visibility(requested[i],False)
        _check(all((c.is_visible() if c else False)==v for c,v in zip(pair,requested)),
               'Vellus visibility change failed')
    except BaseException:
        for c,visible in zip(pair,current):
            if c:
                c.set_visibility(visible,False)
        raise
    return current

def measure(frames, tips, *, radius=1):
    """Measure repeat-stable silhouette changes at the predicted tips and at adjacent controls.

    A changing pixel has disjoint colour intervals across all repeats including release.
    The minimum separation must beat a two-code floor and the larger repeated span.
    """
    import numpy as np
    keys=set(frames)
    _check(keys in ({'off','added'},{'both','stock','added','off'})
           and all(len(v)>=2 for v in frames.values()), 'Use repeated independent strand states')
    first=frames['off'][0]
    h,w=first.shape[:2]
    _check(all(a.shape==(h,w,3) and a.dtype==np.uint8 for shots in frames.values() for a in shots)
           and radius in (0,1,2), 'Expected identical eight-bit camera gates')
    points=np.asarray(tips,dtype=float)
    _check(points.ndim==2 and points.shape[1]==2 and np.isfinite(points).all(),'Invalid projected tips')
    axis=np.arange(-radius,radius+1)
    delta=np.stack(np.meshgrid(axis,axis),axis=-1).reshape(-1,2)
    xy=np.rint(points).astype(int)[:,None,:]+delta[None,:,:]
    def ids(values):
        x,y=values.reshape(-1,2).T
        mask=(x>=0)&(x<w)&(y>=0)&(y<h)
        return np.unique(y[mask]*w+x[mask])
    edge=ids(xy)
    shift=max(8,4*radius+3)
    # Keep both the skin and the exterior control neighbourhoods.
    control=np.setdiff1d(ids(np.concatenate([xy+[shift,0],xy-[shift,0]])),edge)
    def channels(indices):
        if not len(indices):
            return dict(pixels=0)
        bounds={}
        for mode,shots in frames.items():
            samples=np.array([shot.reshape(-1,3)[indices] for shot in shots],dtype=np.int16)
            bounds[mode]=samples.min(axis=0),samples.max(axis=0)
        def compare(a,b):
            alo,ahi=bounds[a]
            blo,bhi=bounds[b]
            gap=np.maximum(alo-bhi,blo-ahi)
            noise=np.maximum(ahi-alo,bhi-blo)
            event=(gap>np.maximum(noise,2)).any(axis=1)
            change=(alo.astype(float)+ahi-blo-bhi)*.5
            size=np.abs(change).max(axis=1)
            return dict(stable=int(event.sum()),fraction=float(event.mean()),
                        peak=float(size.max()),p95=float(np.percentile(size,95)),
                        p95_noise=float(np.percentile(noise.max(axis=1),95)),
                        bright=int((event&(change.sum(axis=1)>0)).sum()),
                        dark=int((event&(change.sum(axis=1)<0)).sum()))
        result=dict(pixels=len(indices),added=compare('added','off'))
        if 'stock' in keys:
            result.update(stock=compare('stock','off'),extra_over_stock=compare('both','stock'),
                          stock_over_extra=compare('both','added'),combined=compare('both','off'))
        return result
    return dict(tips=len(points),edge=channels(edge),control=channels(control))
