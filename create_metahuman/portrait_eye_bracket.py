"""One-eye texture trials and measured iris aperture witnesses.

The native entry points use only UE and its bridge. Sensor tests import
numerical dependencies lazily and use the registered optical worker.
"""
import json
import math


def inspect(ue,texture):
    probe = ue.CreateMHTextureProbe
    result = json.loads(probe.read_portrait_texture(texture))
    if (result.get('virtual') is not False or len(result.get('source',''))<32
            or not 1<=result['width']<=8192 or not 1<=result['height']<=8192
            or not 1<=result['mips']<=1+math.floor(math.log2(max(result['width'],result['height'])))):
        raise ValueError('Need a registered nonvirtual texture with source pixels')
    return result


def freeze(ue,source,sampler,*,width,height):
    """Compile a resident private copy with the exact source sampler settings.

    Compression and mips matter. A source digest cannot establish sampled
    pixel identity. Always measure an unmodified render control separately.
    """
    prior = inspect(ue,sampler)
    if prior['width']!=width or prior['height']!=height:
        raise ValueError('Incompatible sampler dimensions')
    item = ue.CreateMHTextureProbe.freeze_portrait_texture(source,sampler,False)
    if not item or item in (source,sampler) or not item.get_path_name().startswith('/Engine/Transient.'):
        raise RuntimeError('Expected an independent transient optical texture')
    actual = inspect(ue,item)
    if (any(actual[k]!=prior[k] for k in ('width','height','compression','srgb','pixel_format'))
            or actual.get('resident')!=actual['mips'] or actual['mips']<prior['mips']
            or (source==sampler and actual['source']!=prior['source'])):
        raise RuntimeError('Different native source, sampler or incomplete mip chain')
    return item,dict(sampler=prior,compiled=actual)


def glare(view):
    """Mask compact highlights separately from the bright scleral boundary.

    The colour layer keeps the original strict rejection as well. The arc
    detector may inspect the outer sclera but excludes clipping, lamp cores,
    and their immediate neighbourhood. No inpainting.
    """
    import numpy as np
    from scipy.ndimage import gaussian_filter,binary_dilation,label
    rgb = np.asarray(view['rgb'])
    p = np.asarray(view['pixels'])
    old = np.asarray(view['valid'])
    r = float(view['fit']['radius'])
    if (rgb.ndim!=3 or rgb.shape[-1]!=3 or rgb.dtype!=np.uint8 or not math.isfinite(r)
            or r<5 or p.shape!=rgb.shape[:2]+(2,) or old.shape!=rgb.shape[:2]
            or old.dtype!=np.bool_ or not np.isfinite(p).all()):
        raise ValueError('Expected an observed sensor patch')
    gray = rgb@np.array([.2126,.7152,.0722])
    rho = np.linalg.norm(p-view['fit']['centre'],axis=2)/r
    high = gray-gaussian_filter(gray,max(.9,.15*r))
    patches,count = label((rho<1.12)&(gray>74.)&(high>16.),np.ones((3,3)))
    sizes = np.bincount(patches.ravel(),minlength=count+1)
    bright = ((patches>0)&(sizes[patches]<=max(4.,.15*r*r)))|(rgb.max(2)>=248)
    marks = view['row'].get('glint',{})
    if marks.get('pixel') is not None:
        radius = max(1.5,(max(1.,marks.get('area_px',1.))/math.pi)**.5)
        bright |= np.linalg.norm(p-np.asarray(marks['pixel']),axis=2)<=radius
    cores = binary_dilation(bright,iterations=max(1,int(round(r*.04))))
    valid = old&~cores
    groups = label(bright&(rho<.98),np.ones((3,3)))[1]
    return dict(view,valid=valid,glare=cores|view['glare'],cores=cores,highlights=dict(
        components=int(groups),rejected=int((cores&(rho<.98)).sum()),additional=int((old&cores).sum()),
        retained=int(valid.sum()),leak=int((cores&valid).sum())))


def arc(worker,view,*,factor=1.):
    """Signed radii from colour transitions on each side of the projected iris.

    Score fixed directions with two stencil widths. Require consistent peak
    location, local support on the bright side, and clearance from the
    independently observed lid aperture. No shift or scale is learned.
    """
    import numpy as np
    from scipy.ndimage import map_coordinates, gaussian_filter
    if not math.isfinite(factor) or not .4<=factor<=2.:
        raise ValueError('Invalid projection scale')
    op = worker.op
    model = worker._model(view,factor)
    r = model['radius']
    t = (np.arange(144)+.5)*(2.*np.pi/144.)
    points = np.column_stack((np.cos(t),np.sin(t)))
    rim,ok = op.project(points*op.IRIS,model['yaw'])
    expected = op._pixels(model,rim)
    direction = op._unit(expected-model['centre'])
    step = np.arange(-.45*r,.65*r,.25)
    grid = expected[:,None,:]+direction[:,None,:]*step[None,:,None]
    top,low,inside = op._bounds(view['fit'],grid)
    coords = np.moveaxis((grid-view['lo']-.5)[...,::-1],2,0)
    gray = np.asarray(view['rgb'],float)@op.LUMA
    values = map_coordinates(gaussian_filter(gray,.65),coords,order=1,mode='constant')
    glare_mask = map_coordinates(view['cores'].astype(float),coords,order=1,mode='constant',cval=1.)
    source = inside&(np.minimum(top,low)>.06)&(glare_mask<.001)
    locs,good = [],ok.copy()
    for gap in (3,5):
        n = len(step)-2*gap
        if n<3:
            return dict(left={'status':'insufficient'},right={'status':'insufficient'})
        eligible = np.logical_and.reduce([source[:,k:k+n] for k in range(2*gap+1)])
        gain = values[:,2*gap:]-values[:,:-2*gap]
        score = np.where(eligible,gain,-1.)
        k = score.argmax(1)
        idx = np.arange(len(k))
        good &= ((k>0)&(k<n-1)&(score[idx,k]>12.)
                &(values[idx,k+2*gap]>52.))
        locs.append(step[k+gap])
    good &= abs(locs[0]-locs[1])<=.5
    output = {}
    for key,sign in [('left',-1),('right',1)]:
        use = good&(direction[:,0]*sign>.55)
        errors = locs[0][use]
        cells = np.floor(expected[use]+errors[:,None]*direction[use]).astype(int)
        _,ids = np.unique(cells,axis=0,return_index=True)
        errors = errors[ids]
        row = output[key] = dict(status='insufficient',samples=len(errors))
        if len(errors)>=5:
            row.update(status='measured',signed_px=float(np.median(errors)),
                       p90_px=float(np.quantile(abs(errors),.90)),
                       edges_inside=int((errors<-.5).sum()),edges_outside=int((errors>.5).sum()))
    return output
