"""Face texture replay and measured decoder validation without touching a renderer.

Offline replay uses frontmost UV hits, a nearest isotropic mip, a one-frame
feedback delay and a bounded LRU. It never labels these as hardware counters.
"""
from collections import OrderedDict
from time import perf_counter

import numpy as np

if __package__:
    from . import portrait_runtime as runtime, portrait_runtime_surfaces as surface
else:
    import portrait_runtime as runtime, portrait_runtime_surfaces as surface


def _edges(tri,uv):
    """Mark only edges shared by triangles with discontinuous UV coordinates."""
    a,b = tri[:,[1,2,0]],tri[:,[2,0,1]]
    code = np.minimum(a,b)*(int(tri.max())+1)+np.maximum(a,b)
    order = np.argsort(code.ravel(),kind='stable')
    paired = np.flatnonzero(np.diff(code.ravel()[order])==0)
    x,y = order[paired],order[paired+1]
    forward = (a<=b)[...,None]
    start = np.where(forward,uv[:,[1,2,0]],uv[:,[2,0,1]])
    end = np.where(forward,uv[:,[2,0,1]],uv[:,[1,2,0]])
    endpoints = np.concatenate((start,end),axis=-1).reshape(-1,4)
    breaks = np.max(abs(endpoints[x]-endpoints[y]),axis=1)>1.e-5
    seam = np.zeros(tri.size,bool)
    seam[x[breaks]] = seam[y[breaks]] = True
    return seam.reshape(tri.shape)


def _seam_pixels(tri,xyz,camera,axes,breaks,width,step):
    """Probe both banks of every potentially visible UV break at pixel density."""
    local = (xyz-camera['at'])@axes.T
    screen = width*.5+camera['focal']*local[:,:2]/np.maximum(local[:,2:],1.e-8)
    centers = []
    for face,corner in np.argwhere(breaks):
        i,j = tri[face,[(corner+1)%3,(corner+2)%3]]
        if i>=j or min(local[i,2],local[j,2])<=0.:
            continue
        a,b = screen[[i,j]]
        if np.any((np.maximum(a,b)<-2.)|(np.minimum(a,b)>width+2.)):
            continue
        length = np.linalg.norm(b-a)
        if length<1.e-6:
            continue
        count = min(int(np.ceil(length)),width*2)
        across = (b-a)[::-1]*[-1.,1.]/length
        p = a+(b-a)*((np.arange(count)[:,None]+.5)/count)
        centers.append(np.floor(p[:,None,:]+across*np.array([[-1.45],[-.5],[.5],[1.45]])))
    if not centers:
        return np.empty((0,2))
    xy = np.concatenate(centers).reshape(-1,2).astype(int)
    inside = ((xy>=0)&(xy<width)).all(1)
    duplicate = ((xy%step)==step//2).all(1)
    return np.unique(xy[inside & ~duplicate],axis=0)+.5


def project(points,triangles,uv,camera,*,width=2048,step=6,refine_seams=False):
    """Return UV samples and perspective-correct pixel derivatives on one mesh.

    Input camera focal length is measured in pixels at the requested square
    frame width. UV Y increases down. Hair and other meshes are excluded.
    """
    from igl.embree import line_mesh_intersection
    xyz = np.asarray(points,float)
    tri = np.asarray(triangles,np.int64)
    tex = np.asarray(uv,float)
    if (len(tri)==0 or tri.ndim!=2 or tri.shape[1]!=3 or tri.min()<0 or tri.max()>=len(xyz)
            or tex.shape!=tri.shape+(2,) or not np.isfinite(tex).all() or not np.isfinite(xyz).all()
            or width<2 or type(step)!=int or step<1):
        raise ValueError('Expected triangulated geometry, per-corner UVs and a positive sampling step')
    axes = np.array([camera[k] for k in ('right','down','ahead')])
    if not np.allclose(axes@axes.T,np.eye(3),atol=2.e-5):
        raise ValueError('Expected orthonormal camera axes')
    f = runtime._positive(camera['focal'])
    centers = np.arange(step//2,width,step)+.5
    grid = np.stack(np.meshgrid(centers,centers),axis=-1).reshape(-1,2)
    regular = len(grid)
    breaks = _edges(tri,tex)
    if refine_seams:
        probes = _seam_pixels(tri,xyz,camera,axes,breaks,width,step)
        grid = np.vstack((grid,probes))
    rays = np.column_stack(((grid-.5*width)/f,np.ones(len(grid))))@axes
    origin = np.repeat([camera['at']],len(grid),axis=0).astype(float)
    ids,u,v = line_mesh_intersection(origin,rays,xyz,tri.astype('i4')).T
    valid = np.isfinite(ids)&(ids>=0)&(ids<len(tri))
    indices = ids[valid].astype(int)
    weights = np.column_stack((1.-u[valid]-v[valid],u[valid],v[valid]))
    p = (xyz[tri[indices]]-camera['at'])@axes.T
    z = p[...,2]
    screen = p[...,:2]*f/np.maximum(z[...,None],1.e-10)
    ab = screen[:,1:]-screen[:,:1]
    ok = (z.min(1)>0.)&(abs(np.linalg.det(ab))>1.e-8)
    if not ok.any():
        raise ValueError('No frontmost geometry in the replay camera')
    indices,weights,ab,z = [a[ok] for a in (indices,weights,ab,z)]
    # d(barycentric_screen)/d(pixel), followed by perspective divide.
    grad = np.linalg.inv(ab)
    gradient = np.concatenate((-grad.sum(axis=2,keepdims=True),grad),axis=2)
    tc = tex[indices]
    hit = (tc*weights[...,None]).sum(1)
    depth = np.sum(weights*z,axis=1)
    derivatives = (gradient/z[:,None,:]) @ (tc-hit[:,None,:])*depth[:,None,None]
    distance = weights*z/depth[:,None]/np.maximum(np.linalg.norm(gradient,axis=1),1.e-9)
    seam = np.any(breaks[indices]&(distance<=2.),axis=1)
    base = np.flatnonzero(valid)[ok]<regular
    # Discard seam probes occluded by an unrelated foreground triangle.
    selected = base|seam
    return dict(uv=hit[selected],derivatives=derivatives[selected],seam=seam[selected],
                regular=base[selected],step=step)


def _sample(field,uv):
    from scipy.ndimage import map_coordinates
    coords = uv[:,::-1].T*len(field)-.5
    return np.column_stack([map_coordinates(c,coords,order=1,mode='nearest',output=np.float32)
                            for c in np.moveaxis(field,-1,0)])


def _error(a,b,mask):
    if not mask.any():
        return dict(samples=0)
    delta = (a[mask]-b[mask]).astype(float)
    return dict(samples=int(mask.sum()),rmse=np.sqrt(np.mean(delta**2,axis=0)).tolist(),
                p95=np.percentile(abs(delta),95,axis=0).tolist(),maximum=abs(delta).max(0).tolist())


def replay(field,frames,*,tile=128,border=4,capacity=32,uploads=12,bytes_per_texel=8):
    """Compare sparse UV samples at full resolution, requested mip and fallback.

    All texels within one mip are from a single source. The coarsest level
    fitting one tile is always present. Coarser levels share this frozen tail
    in the model. Allocator overhead, filtering and hardware timings are absent.
    """
    start = perf_counter()
    source = np.asarray(field,dtype=np.float32)
    size = len(source)
    if (source.ndim!=3 or source.shape[1]!=size or size&(size-1) or not np.isfinite(source).all()
            or not 1<=source.shape[2]<=4 or any(type(v)!=int or v<1 for v in
            (tile,capacity,uploads,bytes_per_texel)) or tile>=size or tile&(tile-1)
            or type(border)!=int or not 0<=border<tile/2):
        raise ValueError('Invalid linear texture or page geometry')
    mips = [source]
    while len(mips[-1])>tile:
        a = mips[-1]
        mips.append(.25*(a[::2,::2]+a[1::2,::2]+a[::2,1::2]+a[1::2,1::2]))
    tail = len(mips)-1
    cache,queue = OrderedDict(),[]
    stats = []
    page_bytes = bytes_per_texel*(tile+2*border)**2
    for frame in frames:
        uv = np.mod(np.asarray(frame['uv'],float),1.)
        deriv = np.asarray(frame['derivatives'],float)
        seam = np.asarray(frame['seam'])
        n = len(uv)
        regular = np.asarray(frame.get('regular',np.ones(n,bool)))
        if (not n or uv.shape!=(n,2) or deriv.shape!=(n,2,2) or seam.dtype!=np.bool_ or
                seam.shape!=(n,) or regular.shape!=(n,) or regular.dtype!=np.bool_ or not regular.any()
                or not np.isfinite(uv).all() or not np.isfinite(deriv).all()):
            raise ValueError('Expected finite UV samples, derivatives and seam labels')
        loaded = queue[:uploads]
        for page in loaded:
            cache[page] = None
            if len(cache)>capacity:
                cache.popitem(last=False)
        footprint = np.linalg.norm(deriv,axis=2).max(1)*size
        level = np.clip(np.floor(.5+np.log2(np.maximum(footprint,1.))),0,tail).astype(int)
        # One page request per sample. Count unique misses and affected
        # samples separately as they are different quantities.
        stride = size//tile
        page_id = lambda mip,x,y: (mip*stride+y)*stride+x
        xy = (uv*(stride>>level)[:,None]).astype(int)
        requested = page_id(level,*xy.T)
        unique,inverse = np.unique(requested,return_inverse=True)
        # Extra seam samples are independent observers. Keep their density
        # out of feedback ranking and request counts.
        counts = np.bincount(inverse[regular],minlength=len(unique))
        fallback = np.empty(len(unique),int)
        missing = []
        for j,page in enumerate(unique):
            mip,x,y = page//(stride*stride),page%stride,(page//stride)%stride
            if counts[j] and mip<tail and page not in cache:
                missing.append((int(counts[j]),int(page)))
            while mip<tail and page_id(mip,x,y) not in cache:
                mip,x,y = mip+1,x//2,y//2
            if counts[j] and mip<tail:
                cache.move_to_end(page_id(mip,x,y))
            fallback[j] = mip
        queue = [k for _,k in sorted(missing,key=lambda p:(-p[0],p[1]))]
        used = fallback[inverse]
        def sample(levels):
            result = np.empty((n,source.shape[2]),np.float32)
            for i,image in enumerate(mips):
                at = levels==i
                if at.any():
                    result[at] = _sample(image,uv[at])
            return result
        resident = _sample(source,uv)
        ideal = sample(level)
        actual = sample(used)
        stats.append(dict(frame=len(stats),cut=bool(frame.get('cut')),camera=frame.get('camera'),
            samples=int(regular.sum()),extra_seam_samples=int((~regular).sum()),
            requested_mip=np.bincount(level[regular],minlength=tail+1).tolist(),
            available_mip=np.bincount(used[regular],minlength=tail+1).tolist(),unique_misses=len(missing),
            fallback_samples=int(((used!=level)&regular).sum()),loaded=len(loaded),modeled_bytes=(len(cache)+1)*page_bytes,
            error={name:dict(seam=_error(a,b,seam),interior=_error(a,b,~seam)) for name,a,b in
                   (('mip_only',resident,ideal),('fallback_only',ideal,actual),('total',resident,actual))}))
    if not stats:
        raise ValueError('Empty texture replay')
    return dict(scope='offline sparse UV replay',native_counter=False,frames=stats,
                tile=tile,border=border,upload_limit=uploads,cache_pages=capacity,tail_mip=tail,
                resident_payload_bytes=size*size*bytes_per_texel,virtual_capacity_bytes=(capacity+1)*page_bytes,
                page_bytes=page_bytes,cpu_replay_seconds=perf_counter()-start)


def measured(data):
    """Use only frame-matched, face-scoped counters. Reject global VT statistics."""
    if data.get('counter_scope')!='face' or not data.get('hardware'):
        raise ValueError('Require face-scoped native page telemetry and hardware')
    for phase in ('resident','virtual'):
        for row in data[phase]:
            missing = set(('gpu_ms','frame_ms','resident_bytes','requested_mip','mip'))-row.keys()
            if missing:
                raise ValueError('Missing native measurements '+str(sorted(missing)))
            for key in ('mip','requested_mip'):
                if runtime._number(row[key])<0:
                    raise ValueError('Negative mip level')
    result = runtime._textures(data)
    for old,new,report in zip(data['resident'],data['virtual'],result['pairs'],strict=True):
        report.update(requested_mip=new['requested_mip'],served_mip=new['mip'],resident_mip=old['mip'])
    result.update(scope='measured paired texture frames',hardware=data['hardware'],native_counter=True)
    return result


def heldout(audit,frames,axes):
    """Verify whole-frame holdout against actual camera, key and curve fingerprints.

    Never convert CPU proxy throughput to a native shader time.
    """
    check = surface.decoder(dict(dna=audit['inputs']['dna'],audit=audit))
    report = {}
    regions = None
    for name,fold in audit['folds'].items():
        if not axes.get(name):
            raise ValueError('Missing expected holdout axis')
        for axis in axes[name]:
            if axis not in ('view','light','expression'):
                raise ValueError('Unknown holdout axis')
            train = {frames[f][axis] for f in fold['train']}
            test = {frames[f][axis] for f in fold['holdout']}
            if not all(train|test) or train&test:
                raise ValueError('Leaked '+axis+' in '+name)
        tests = {}
        for label,rows in fold['results'].items():
            if regions is None:
                regions = set(rows)
            if set(rows)!=regions:
                raise ValueError('Missing held-out region')
            tests[label] = {}
            for region,error in rows.items():
                values = [runtime._number(error[k]) for k in
                          ('rmse','repeat_rmse','predicted_vs_repeat','mean_prior_rmse','bright_luma_rmse','bright_luma_repeat')]
                if min(values)<0 or not runtime._positive(error['pixels']):
                    raise ValueError('Invalid holdout scores')
                rmse,repeat,reverse,prior,bright,noise = values
                tests[label][region] = dict(error,within_repeat=max(rmse,reverse)<=repeat,
                    better_than_prior=rmse<prior,highlights_within_repeat=bright<=noise)
        report[name] = dict(axes=axes[name],training=check['folds'][name]['cost'],tests=tests)
    gpu = audit.get('gpu') or {}
    return dict(scope='held-out display RGB proxy',folds=report,weights_only_bytes=max(
        m['training']['weights_bytes'] for m in report.values()),training_device=audit.get('train_device'),
        cpu=audit.get('cpu'),proxy_gpu=gpu,native_gpu_ms=check['native_gpu_ms'],
        paired_gpu_comparison=False,native_replacement=False)
