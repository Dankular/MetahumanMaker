"""Linear-light isolation for a fitted face. The renderer owns the camera and assets.

The capture settings are usable in native Python without scientific packages.
All statistics operate on registered, visible sensor samples, never map texels
counted as rendered observations. The two sides and different poses stay separate.
"""


def flags(component):
    """SceneCapture flags only. No global viewport flags or renderer switches."""
    if component not in ('black','direct','indirect','both'):
        raise ValueError('Unknown light component')
    indirect = component in ('indirect','both')
    return dict(DirectLighting=component in ('direct','both'),SkyLighting=indirect,
                GlobalIllumination=indirect,LumenGlobalIllumination=indirect,
                ReflectionEnvironment=indirect,LumenReflections=indirect,
                ScreenSpaceReflections=indirect,AmbientOcclusion=indirect,
                MotionBlur=False,Bloom=False,LensFlares=False,EyeAdaptation=False,
                AntiAliasing=False,TemporalAA=False)


def configure(unreal, lens, component):
    """Read back the exact per-lens switches, including the black control."""
    requested = flags(component)
    lens.show_flag_settings = [unreal.EngineShowFlagsSetting(show_flag_name=k,enabled=v)
                               for k,v in requested.items()]
    values = list(lens.show_flag_settings)
    actual = {str(row.show_flag_name):bool(row.enabled) for row in values}
    if actual!=requested or len(values)!=len(requested):
        raise RuntimeError('Scene capture did not retain the requested lighting flags')
    return actual


def split(stock, fitted, fields):
    """Build controls from *the sampled textures*, preserving the other channels.

    The native visibility envelope may reduce authored access to the measured
    horizon, but must never multiply the two. Check in the target half format.
    """
    import numpy as np
    source,changed = [np.asarray(v,np.float32) for v in (stock,fitted)]
    if (source.shape!=changed.shape or source.ndim!=3 or source.shape[-1]!=4
            or min(source.shape[:2])<2):
        raise ValueError('Expected paired linear RGBA maps')
    access,support,scatter,lip = [np.asarray(fields[k],np.float32) for k in
                                  ('access','support','lip_scatter','cosmetic')]
    if any(v.shape!=source.shape[:2] for v in (access,support,scatter,lip)):
        raise ValueError('Field shape mismatch')
    if any(not np.isfinite(v).all() or v.min()<0. or v.max()>1.
           for v in (source,changed,access,support,scatter,lip)):
        raise ValueError('Outside linear material range')
    n = 2.*source[...,:3]-1.
    w = support*((np.linalg.norm(n,axis=2)>.25)&(n[...,2]>0))
    expected = source[...,3]-w*np.maximum(source[...,3]-access,0.)
    if (not np.array_equal(expected.astype('f2'),changed[...,3].astype('f2'))
            or not np.array_equal(source[w==0],changed[w==0])
            or (scatter>lip+1.e-6).any()):
        raise ValueError('Visibility multiplied, unsupported region changed or lip mask escaped')
    direction = source.copy()
    direction[...,:3] = changed[...,:3]
    alpha = source.copy()
    alpha[...,3] = changed[...,3]
    clear = source.copy()
    clear[...,3] = 1.
    return dict(stock=source,direction=direction,access=alpha,fitted=changed,clear=clear,
                scatter=np.repeat(scatter[...,None],4,axis=2))


def _read(samples):
    import numpy as np
    a = np.asarray(samples,np.float64)
    if a.ndim!=3 or a.shape[0]!=2 or a.shape[2]!=3 or not np.isfinite(a).all() or abs(a).max(initial=0.)>65504.:
        raise ValueError('Need two finite, matched RGB16F sample sets')
    return a


def _step(a):
    import numpy as np
    # One ULP of the largest contributing half-float, including subnormals.
    return np.exp2(np.maximum(-24,np.frexp(np.max(abs(a),axis=(0,2)))[1]-11))


def response(before, after, xy, *, release=None):
    """Two-way repeat test with disjoint spatial blocks and optional return.

    Keep the smallest same-sign response across all before/after pairings.
    Changes indistinguishable from quantization or either repeat do not count.
    This detects a response and does not infer a better material from its size.
    """
    import numpy as np
    a,b = _read(before),_read(after)
    p = np.asarray(xy)
    if (a.shape!=b.shape or p.shape!=(a.shape[1],2) or not np.issubdtype(p.dtype,np.integer)
            or (p<0).any() or len(np.unique(p,axis=0))!=len(p)):
        raise ValueError('Expected independent registered sensor cells')
    if release is not None:
        c = _read(release)
        if c.shape!=a.shape:
            raise ValueError('Different return sample set')
        a = np.concatenate((a,c))
    tile = p//8
    split = tile.sum(1)%2
    rgb_floor = np.maximum(_step(a),_step(b))
    x,y = (v@[.2126,.7152,.0722] for v in (a,b))
    noise = np.maximum(np.ptp(x,axis=0),np.ptp(y,axis=0))
    bound = np.maximum(noise,rgb_floor)
    plus = y.min(0)-x.max(0)
    minus = x.min(0)-y.max(0)
    strength = np.maximum(plus,minus)
    stable = strength>bound
    parts = []
    for k in (0,1):
        select = split==k
        count = int(select.sum())
        n = len(np.unique(tile[select],axis=0))
        item = dict(samples=count,tiles=n,status='insufficient')
        parts.append(item)
        if count<12 or n<2:
            continue
        cells = stable&select
        changed = len(np.unique(tile[cells],axis=0))
        # A few isolated hot pixels don't establish a regional effect.
        lo = min(float(np.linalg.norm(d[select]-e[select])) for d in x for e in y)
        floor = float(np.linalg.norm(bound[select]))
        supported = changed>=2 and int(cells.sum())>=4 and lo>floor
        item.update(status='detected' if supported else 'within_noise',
                    min_rms=lo/count**.5,repeat_rms=floor/count**.5,changed_tiles=changed,
                    brighter=int((select&(plus>bound)).sum()),darker=int((select&(minus>bound)).sum()),
                    control_median=float(np.median(x[:,select])),trial_median=float(np.median(y[:,select])))
    status = ('detected' if all(q['status']=='detected' for q in parts) else
              'insufficient' if any(q['status']=='insufficient' for q in parts) else 'within_noise')
    return dict(status=status,partitions=parts,samples=len(p),changed=int(stable.sum()),
                brighter=int((plus>bound).sum()),darker=int((minus>bound).sum()))


def lighting(black, direct, indirect, full, xy):
    """Require actual energy for each term. Report, never assume, additivity."""
    import numpy as np
    dark,a,b,c = map(_read,(black,direct,indirect,full))
    tests = {k:response(dark,value,xy) for k,value in [('direct',a),('indirect',b),('both',c)]}
    lit = {k:row['status']=='detected' and all(q['trial_median']>q['control_median'] and
                                             q['brighter']>q['darker'] for q in row['partitions'])
           for k,row in tests.items()}
    delta = (a+b-c-dark)@[.2126,.7152,.0722]
    energy = (c-dark)@[.2126,.7152,.0722]
    scale = np.linalg.norm(energy)
    return dict(sources=lit,resolved=all(lit.values()),tests=tests,
                relative_interaction=float(np.linalg.norm(delta)/scale) if scale>0. else None)


def border(alpha, wet, outer, xy):
    """Report each real mask transition on a projected visible lip.

    A run must connect skin to the interior in the same sensor column.
    Mouth holes, missing geometry and separate disconnected runs are not
    bridged. A mask transition alone says nothing about a specular ridge.
    """
    import numpy as np
    a,w,d = (np.asarray(v,float) for v in (alpha,wet,outer))
    p = np.asarray(xy)
    if (p.shape!=(len(a),2) or not np.issubdtype(p.dtype,np.integer) or (p<0).any()
            or len(np.unique(p,axis=0))!=len(p) or any(t.shape!=(len(p),) or not np.isfinite(t).all()
            or t.min(initial=0)<0 or t.max(initial=0)>1. for t in (a,w,d))):
        raise ValueError('Invalid visible lip samples')
    widths = []
    for x in np.unique(p[:,0]):
        select = np.flatnonzero(p[:,0]==x)
        take = select[np.argsort(p[select,1])]
        for ids in np.split(take,np.flatnonzero(np.diff(p[take,1])!=1)+1):
            definite = np.flatnonzero((a[ids]<=.1)|(a[ids]>=.9))
            for i,j in zip(definite[:-1],definite[1:]):
                if (a[ids[i]]>.5)!=(a[ids[j]]>.5):
                    widths.append(int(j-i-1))
    return dict(samples=len(p),wet=int((w>.5).sum()),outer=int((d>.5).sum()),
                overlap=int(((w>.5)&(d>.5)).sum()),transitions=len(widths),
                hard=sum(v==0 for v in widths),intermediate_median=float(np.median(widths)) if widths else None)
