"""Fit and round-trip one installed PatchBlend face without replacing its rig.

The host provides its DNA reader and licensed calibration data. The writer
works on a bytearray in memory and only returns after validation. The caller
owns any file commit or editor preview. Native units are centimetres.
"""
import struct

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

if __package__:
    from .portrait_dna import parts_from
else:
    from portrait_dna import parts_from


def columns(base):
    # PatchBlendModel.cpp, State::SerializeToVector in the installed engine.
    # Keep quaternion, scale, structural fields and high-order modes untouched.
    if np.shape(base) != (1397,) or not np.isfinite(base).all() or base[0] != 22:
        raise ValueError('Unrecognized UE face. Recheck the version before probing.')
    j, cols, groups = 1, [], []
    for _ in range(int(base[0])):
        if j+8 >= len(base):
            raise ValueError('Truncated patch layout')
        n = int(base[j+8])
        if n <= 0 or n != base[j+8] or abs(np.linalg.norm(base[j+1:j+5])-1) > 0.001:
            raise ValueError('Invalid region')
        cols.extend(range(j+5, j+8))
        groups.extend(['position'] * 3)
        cols.extend(range(j+9, j+9+min(n,24)))
        groups.extend(['shape'] * min(n,24))
        j += 9+n
    if j != len(base):
        raise ValueError('Unexpected coefficient layout')
    return np.array(cols), np.array(groups)


def calibrated(reader, shape, calibration):
    """Evaluate the same 22 patch transforms on both bind pivots and vertices."""
    columns(shape)
    ref,regions = reader['components'](calibration)
    result = np.zeros_like(ref,dtype=float)
    j = 1
    for ids,w,modes in regions.values():
        n = len(modes)
        if shape[j+8]!=n:
            raise ValueError('Different region basis')
        xyz = ref[ids].astype(float)
        local = xyz-xyz.mean(0)+np.einsum('i,ijk->jk',shape[j+9:j+9+n],modes)
        points = Rotation.from_quat(shape[j+1:j+5]).apply(local)*shape[j]+shape[j+5:j+8]
        result[ids] += w[:,None]*points
        j += 9+n
    if j!=len(shape) or result.shape!=(30705,3):
        raise ValueError('Unexpected bind calibration')
    return result[:870],result[870:]


def put_columns(cursor,at,values):
    if not np.isfinite(values).all():
        raise ValueError('Invalid geometry')
    for v in values.T:
        n, = struct.unpack_from('>I',cursor.data,at)
        if n!=len(v):
            raise ValueError('Mismatched DNA array')
        at += 4
        cursor.data[at:at+4*n] = np.asarray(v,dtype='>f4').tobytes()
        at += n*4


def normals(points,triangles,original):
    a,b,c = points[triangles].transpose(1,0,2)
    area = np.cross(b-a,c-a)
    n = np.zeros_like(points,dtype=float)
    for ids in triangles.T:
        np.add.at(n,ids,area)
    length = np.linalg.norm(n,axis=1)
    valid = length>1e-10
    n[valid] /= length[valid,None]
    n[~valid] = original[~valid]
    return n


def encode(reader,data,lods,translations):
    """Keep the original behavior, RBFs, pose space, weights and indices byte-for-byte."""
    out = bytearray(data)
    layers = reader['layers'](out)
    d = layers['defn']
    for _ in range(4):
        d.vector('u2')
        for _ in range(d.number()):
            d.vector('u2')
    for _ in range(5):
        d.names()
    parts = d.names()
    for _ in range(3):
        d.vector('u2')
    put_columns(d,d.at,translations)
    g = layers['geom']
    if g.number()!=len(parts) or len(parts)!=50:
        raise ValueError('Unexpected mesh layout')
    offsets = [0]*8
    for part in parts:
        level = int(part.split('_lod')[1].split('_')[0])
        end = g.number()+g.at
        pos = g.at
        source = g.columns()
        g.columns(2)
        normal_pos = g.at
        original = g.columns()
        ids = g.vector('u4')
        g.vector('u4')
        if not np.array_equal(ids,g.vector('u4')):
            raise ValueError('Split normals require a different layout')
        faces = [g.vector('u4') for _ in range(g.number())]
        triangles = ids[np.array([(f[0],f[i-1],f[i]) for f in faces for i in range(2,len(f))])]
        start = offsets[level]
        offsets[level] += len(source)
        xyz = lods[level][start:offsets[level]]
        if xyz.shape!=source.shape or np.max(np.linalg.norm(xyz-source,axis=1))>30:
            raise ValueError(f'Unexpected mesh order in {part}')
        put_columns(g,pos,xyz)
        put_columns(g,normal_pos,normals(xyz,triangles,original))
        g.at = end
    if offsets!=[len(v) for v in lods]:
        raise ValueError('Extra vertices in the preview')
    before = reader['layers'](data)
    for name in set(before)-{'defn','geom'}:
        if before[name].data != layers[name].data:
            raise ValueError(f'Unexpected change to {name}')
    _,_,meshes,(_,_,rest) = reader['read_face'](out)
    if not np.allclose(rest[:,:3],translations,atol=1e-5) or any(
        not np.array_equal(m.xyz,lods[0][i:i+len(m.xyz)])
        for i,m in zip([0,24049,28955,29725,31047],meshes,strict=True)):
        raise ValueError('DNA round trip failed')
    return bytes(out)


def neck_weight(xyz,p):
    """Keep the collar seam exactly native. Fade out below the jaw and behind the ears."""
    unit = (p['L_Eye'][0]-p['R_Eye'][0])/6.3
    _,y,z = ((xyz-p['C_Chin'])/unit).T
    def smooth(x):
        x = np.clip(x,0.,1.)
        return x*x*(3.-2.*x)
    return smooth((5.5-y)/8.5)*(1.-smooth((z+6.6)/3.2)*smooth((y+5.6)/4.))


def safe(v,t,q):
    def normals(m):
        a,b,c = m[t].transpose(1,0,2)
        return np.cross(b-a,c-a)
    a,b = normals(v),normals(q)
    area = np.sum(a*a,axis=1)
    return (np.isfinite(q).all() and np.all(np.sum(a*b,axis=1)[area>1e-10]>.15*area[area>1e-10])
            and np.linalg.norm(q-v,axis=1).max()<1.2)


def weights_at(samples, mesh, faces):
    """Fixed rest-space material correspondence using the nearest triangle."""
    import igl
    from scipy.sparse import coo_matrix
    dist,idx,closest = igl.point_mesh_squared_distance(samples,mesh,faces)
    tri = faces[idx]
    b = igl.barycentric_coordinates(closest, *(mesh[tri[:,j]] for j in range(3)))
    if (not np.isfinite(b).all() or np.abs(b.sum(1)-1.).max()>1.e-6 or
            b.min() < -1.e-6 or b.max()>1.+1.e-6):
        raise ValueError('Ill-conditioned rest triangle')
    b = np.maximum(0.,b)
    b /= b.sum(1,keepdims=True)
    matrix = coo_matrix((b.ravel(),(np.arange(len(samples)).repeat(3),tri.ravel())),
                        shape=(len(samples),len(mesh))).tocsr()
    matrix.eliminate_zeros()
    return matrix


def assemble(*, reader, data, calibration, shape, base, cols, groups, step, scale,
             xyz, tri, markers, pivots, joint_names, parents, bind_rotation):
    """Update all 50 meshes and facial pivots with the same bounded identity step."""
    expected, kinds = columns(base)
    if (not np.array_equal(cols, expected) or not np.array_equal(groups, kinds)
            or np.shape(step) != np.shape(cols) or not np.isfinite(step).all()
            or not np.isfinite(scale) or scale <= 0):
        raise ValueError('Mismatched calibrated blend columns')
    if xyz.shape != (24049,3) or np.shape(bind_rotation) != (len(pivots),3,3):
        raise ValueError('Unexpected face or bind-pose dimensions')
    p = markers
    rest = xyz
    new=shape.copy()
    bounds=np.where(groups=='position',.5,2.)
    new[cols]=base[cols]+np.clip(shape[cols]+step-base[cols],-bounds,bounds)
    j,a=calibrated(reader,shape,calibration)
    k,b=calibrated(reader,new,calibration)
    delta=(b-a)*scale
    levels=parts_from(reader,data)
    hi=levels[0]
    if not np.array_equal(hi['head'],rest):raise ValueError('Different head topology')
    moves=dict(head=delta[:24049],teeth=delta[24049:28295],
               eyeLeft=delta[28295:29065],eyeRight=delta[29065:])
    moves['head']*=(1-neck_weight(hi['head'],p))[:,None]
    # The patch model excludes lash, tear, cartilage and saliva meshes.
    # Transfer from the adjacent deformed skin or teeth in the same rest space.
    def transfer(kind,xyz):
        src=hi[kind]
        dist,ids=cKDTree(src).query(xyz,k=8)
        weights=1./(dist**2+1.e-6)
        return np.einsum('ij,ijk->ik',weights,moves[kind][ids])/weights.sum(1)[:,None]
    lods=[]
    for level,parts in enumerate(levels):
        mapped=[]
        for kind,xyz in parts.items():
            if kind=='head' and level:
                dx=weights_at(xyz.astype(float),rest.astype(float),tri.astype(np.int64))@moves['head']
                dx[neck_weight(xyz,p)>=1]=0
            elif not level and kind in moves:dx=moves[kind]
            else:dx=transfer(kind if kind in moves else 'teeth' if kind=='saliva' else 'head',xyz)
            mapped.append((xyz+dx).astype(np.float32))
        lods.append(np.vstack(mapped))
    face=lods[0][:len(rest)]
    if not safe(rest,tri,face):raise ValueError('Unsafe assembled head')
    joints=pivots.copy()
    for i,name in enumerate(joint_names):
        if name.startswith('FACIAL_') and 'Neck' not in name:
            joints[i]+=(k[i]-j[i])*scale*(1-neck_weight(pivots[i:i+1],p)[0])
    local=np.einsum('nji,nj->ni',bind_rotation[parents],joints-joints[parents])
    local[0]=joints[0]
    payload = encode(reader,data,lods,local)
    offsets = np.linalg.norm(face-rest, axis=1)*10
    return payload, dict(maximum_mm=float(offsets.max()), moved=int((offsets>.01).sum()), lods=len(lods),
                         coefficients={str(c):float(new[c]-shape[c]) for c in cols if new[c]!=shape[c]})


def reusable_step(base, shape, cols, groups, step, solver, prior):
    """Reuse a recorded solution only for round-off within one float32 unit at scale 1."""
    keys = ('basis','method','revision','columns','vertices','target')
    if (not prior or not prior.get('coefficients') or
            any(k not in solver or solver[k] != prior.get('solver', {}).get(k) for k in keys)):
        return None
    if np.shape(step) != np.shape(cols) or np.shape(groups) != np.shape(cols):
        return None
    delta = prior['coefficients']
    if set(delta) - {str(c) for c in cols}:
        return None
    saved = np.array([delta.get(str(c),0.) for c in cols])
    bounds = np.where(groups == 'position', .5, 2.)
    current = base[cols] + np.clip(shape[cols] + step - base[cols], -bounds, bounds) - shape[cols]
    error = np.abs(current - saved)
    if not np.all(error < np.finfo(np.float32).eps):
        return None
    return saved, float(error.max())
