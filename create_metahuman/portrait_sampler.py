"""Verify sampled masks at the fitting resolution before composing portrait detail.

The Unreal helpers do not change defaults or block a running editor. Request
between ticks, draw two independent source copies, cancel in a finally block
and check the rig separately. Numerical verification runs in the map worker.
"""
import math


def request(textures, seconds=15.):
    """Request only bounded, non-virtual native texture mips, once per asset."""
    if not math.isfinite(seconds) or not 1. <= seconds <= 60.:
        raise ValueError('Expected a bounded streaming window')
    unique = {}
    for texture in textures:
        if texture.get_editor_property('virtual_texture_streaming'):
            raise ValueError('Virtual samplers require a separate page-residency proof')
        if (texture.get_editor_property('never_stream') or
                texture.get_editor_property('global_force_mip_levels_to_be_resident')):
            continue
        if not callable(getattr(texture,'set_force_mip_levels_to_be_resident',None)):
            raise ValueError('Expected a streamable texture')
        unique[texture.get_path_name()] = texture
    requested = []
    try:
        for texture in unique.values():
            texture.set_force_mip_levels_to_be_resident(float(seconds),0)
            requested.append(texture)
    except Exception:
        release(requested)
        raise
    return requested


def release(requested):
    """UE sets the residency deadline relative to current time, including negatives."""
    failed = []
    for texture in reversed(requested):
        try:
            texture.set_force_mip_levels_to_be_resident(-1.,0)
        except Exception as error:
            failed.append(str(error))
    if failed:
        raise RuntimeError('Could not expire temporary residency: '+' / '.join(failed))


def _pixels(value):
    import numpy as np
    a = np.asarray(value,np.float32)
    if (a.ndim!=3 or a.shape[-1]!=4 or min(a.shape[:2])<64 or any(n%2 for n in a.shape[:2])
            or not np.isfinite(a).all() or a.min()<0. or a.max()>1.):
        raise ValueError('Expected finite unit linear RGBA samples on an even grid')
    return a


def lattice(value):
    """Detect repeated paired second differences from a bilinear upsample.

    Two adjacent sample phases straddle each original texel centre. Require
    positive correlation AND concentration in those phases, independently on
    both axes. BC block edges can be highly periodic with negative correlation.
    No hit is not a guarantee of native resolution on a flat or filtered map.
    """
    import numpy as np
    a = _pixels(value)
    axes = []
    for plane in (a,a.swapaxes(0,1)):
        d = np.diff(plane,n=2,axis=1)
        total = np.square(d,dtype=float).sum((0,1))
        rows = {}
        for scale in (2,4,8,16,32,64):
            if min(a.shape[:2])<scale*8 or any(n%scale for n in a.shape[:2]):
                continue
            start = (scale//2-2)%scale
            count = len(range(start,d.shape[1]-1,scale))
            x,y = (d[:,k::scale][:,:count] for k in (start,start+1))
            xx,yy = (np.square(t,dtype=float).sum((0,1)) for t in (x,y))
            corr = (x*y).sum((0,1),dtype=float)/np.maximum(np.sqrt(xx*yy),1.e-12)
            impact = (xx+yy)/np.maximum(total,1.e-12)
            rows[scale] = (corr,impact)
        axes.append(rows)
    matches = []
    for scale in axes[0]:
        for channel in range(4):
            corr,share = ([float(row[scale][i][channel]) for row in axes] for i in (0,1))
            if min(corr)>.55 and min(share)>max(.35,2.4/scale if scale>2 else .8):
                matches.append(dict(factor=scale,channel=channel,correlation=corr,share=share))
    return matches


def verify(source, repeat, copy, *, size=None):
    """Reject unstable, coarsely interpolated, or differently sampled native inputs.

    A source is the linear RGBA16F GPU readback of the stock texture. Copy is
    a further readback after transport through the actual material target.
    Every channel including alpha must survive the round trip.
    """
    import numpy as np
    a,b,c = (_pixels(q) for q in (source,repeat,copy))
    if size is not None and tuple(size)!=a.shape[:2]:
        raise ValueError('Unexpected fitting footprint')
    if a.shape!=b.shape or a.shape!=c.shape or not np.array_equal(a,b):
        raise ValueError('Native sampler did not settle')
    if not np.array_equal(a.astype(np.float16),c.astype(np.float16)):
        raise ValueError('Sampled copy changed the linear RGBA16F source')
    hits = lattice(a)
    if hits:
        raise ValueError('Bilinear mip expansion detected at factor '+str(hits[0]['factor']))
    amplitude = np.ptp(a,axis=(0,1))
    return dict(shape=list(a.shape),stable=True,copy_exact=True,range=amplitude.tolist(),
                informative=bool(np.any(amplitude[:3]>1.e-3)))


def compose(surface, originals, *, native, sclera):
    """Build only maps derived from an authored visibility or sclera source.

    The iris normal is derived from fitted fibre height. Preserve that existing
    input. A custom iris can bypass the stock iris diffuse entirely.
    """
    import numpy as np
    stock = {key:_pixels(originals[key]) for key in ('bent','wet.L','wet.R','vessel.L','vessel.R')}
    if any(lattice(a) for a in stock.values()):
        raise ValueError('Need settled native surface and globe samplers')
    bent = _pixels(native(surface,stock['bent']))
    if bent.shape!=stock['bent'].shape or np.any(bent[...,3]>stock['bent'][...,3]+1.e-6):
        raise ValueError('Bent map lost the authored visibility envelope')
    maps = {'bent':bent}
    checks = {}
    for side in 'LR':
        name,normal = 'vessel.'+side,'wet.'+side
        wet,color,stats = sclera(stock[name],stock[normal])
        wet,color = _pixels(wet),_pixels(color)
        if (color.shape!=stock[name].shape or wet.shape!=stock[normal].shape
                or not np.array_equal(color[...,[0,3]],stock[name][...,[0,3]])
                or not np.array_equal(wet[...,2:],stock[normal][...,2:])):
            raise ValueError('Globe texture lost authored packing')
        maps[name],maps[normal],checks[side] = color,wet,stats
    return maps,checks
