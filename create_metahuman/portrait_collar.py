"""Preserve a seated neck boundary when a calibrated body starts to move.

The host provides its reader and the installed body's *imported* bind matrices
and skinning. Reuse its influence order by name. Face and body indices differ.
"""
import hashlib
import struct
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def _directory(data):
    entry = struct.Struct('>4sIII')
    count, = struct.unpack_from('>I',data,7)
    if data[:3]!=b'DNA' or not 1<=count<=16:
        raise ValueError('Unknown DNA directory')
    rows = {}
    end = 11+entry.size*count
    for i in range(count):
        start = 11+i*entry.size
        name,version,offset,size = entry.unpack_from(data,start)
        if name in rows or offset<end or offset+size>len(data):
            raise ValueError('Overlapping DNA records')
        end = offset+size
        rows[name] = start,offset,size
    if not {b'defn',b'geom'}<=rows.keys():
        raise ValueError('Missing rig components')
    return rows


def _skin(reader,data):
    tables = reader['layers'](data)
    d,g = tables['defn'],tables['geom']
    for _ in range(4):
        d.vector('u2')
        for _ in range(d.number()):
            d.vector('u2')
    for _ in range(5):
        d.names()
    parts = d.names()
    if g.number()!=len(parts) or parts[0]!='head_lod0_mesh':
        raise ValueError('Unexpected face mesh order')
    for _ in range(3):
        d.vector('u2')
    d.columns()
    rotations = d.at
    size_pos = g.at
    size = g.number()
    end = g.at+size
    n = len(g.columns())
    g.columns(2)
    g.columns()
    for _ in range(3):
        g.vector('u4')
    for _ in range(g.number()):
        g.vector('u4')
    limit = g.number('H')
    if g.number()!=n or n!=24049 or not 1<=limit<=16:
        raise ValueError('Unexpected head skinning')
    rows = []
    for _ in range(n):
        pos = g.at
        a,b = g.vector(),g.vector('u2')
        if not len(a)==len(b)<=limit:
            raise ValueError('Incomplete face weights')
        rows.append((pos,g.at))
    if g.at>end:
        raise ValueError('Unexpected influence layout')
    return rotations,size_pos,size,limit,rows


def _encode(indices,weights):
    count = struct.pack('>I',len(indices))
    return count+np.asarray(weights,dtype='>f4').tobytes()+count+np.asarray(indices,dtype='>u2').tobytes()


def _rotation(bones,key):
    return Rotation.from_quat(bones[key]['xyzw']).as_matrix()


def rebind(reader, dna, data, *, face_points, body_points, body_weights, face_bones, body_bones,
           tolerance_mm=.005):
    """Match only the 92 welds and shared leaf bind rotations. Keep animation payloads unchanged."""
    if not 0<tolerance_mm<=.01:
        raise ValueError('Invalid native seam tolerance')
    head,body = (np.asarray(z,dtype=float) for z in (face_points,body_points))
    if (head.shape!=(24049,3) or body.shape!=(30455,3) or not np.isfinite(head).all()
            or not np.isfinite(body).all()):
        raise ValueError('Require native LOD0 positions in centimetres')
    distances,other = cKDTree(body).query(head)
    seam = np.flatnonzero(distances*10<=tolerance_mm)
    if len(seam)!=92 or len(set(other[seam]))!=92:
        raise ValueError('Ambiguous neck seam')
    directory = _directory(data)
    rotations,size_pos,size,limit,rows = _skin(reader,data)
    _,names,meshes,(_,parents,rest) = reader['read_face'](data)
    if (list(face_bones)!=['root','pelvis','spine_01','spine_02','spine_03',*names]
            or len(names)!=870 or len(body_bones)!=342
            or np.max(np.linalg.norm(meshes[0].xyz[:,[0,2,1]]-head,axis=1))>.0001):
        raise ValueError('Different head or joint order')
    lookup = {name:i for i,name in enumerate(names)}
    body_order = list(body_bones)
    table = np.asarray(body_weights,dtype=float)
    if (table.ndim!=2 or table.shape[1]!=3 or not np.isfinite(table).all()
            or np.any(table[:,:2]!=np.trunc(table[:,:2])) or np.any(table<0.)
            or table[:,0].max()>=len(body) or table[:,1].max()>=len(body_order)):
        raise ValueError('Invalid body weights')
    grouped = {int(i):[] for i in other[seam]}
    for i,j,w in table:
        if i in grouped and w>0:
            grouped[i].append((body_order[int(j)],float(w)))
    used = set()
    rebuilt = {}
    for i in seam:
        entries = grouped[other[i]]
        if (not 0<len(entries)<=limit or len(set(k for k,w in entries))!=len(entries)
                or abs(sum(w for k,w in entries)-1.)>.0001
                or any(k not in lookup or k.startswith('FACIAL_') for k,w in entries)):
            raise ValueError('Cannot transfer neck weights')
        idx = np.array([lookup[k] for k,w in entries])
        weights = np.array([w for k,w in entries])
        seq = np.argsort(idx)
        used.update(k for k,w in entries)
        rebuilt[int(i)] = idx[seq],weights[seq]/weights.sum()

    # Joint rotations in DNA local space reflect Unreal Y. Only a leaf
    # without children may be changed without moving other bind transforms.
    flip = np.diag([1.,-1.,1.])
    rotations_out = {}
    for key in sorted(used):
        idx = lookup[key]
        a,b = _rotation(face_bones,key),_rotation(body_bones,key)
        if face_bones[key]['parent']!=body_bones[key]['parent']:
            raise ValueError('Cannot change a shared joint parent')
        if np.linalg.norm(a-b)<2.5e-5:
            continue
        if idx==0 or idx in parents or np.linalg.norm(a-b)>.6:
            raise ValueError('Require a full hierarchical bind refit')
        if not np.allclose(flip@Rotation.from_euler('xyz',rest[idx,3:6],degrees=True).as_matrix()@flip,a,atol=1.e-6):
            raise ValueError('Changed native joint convention')
        rotations_out[key] = Rotation.from_matrix(flip@b@flip).as_euler('xyz',degrees=True)

    original = directory[b'geom'][1]
    result = bytearray(data[:original+rows[0][0]])
    for i,(start,end) in enumerate(rows):
        if i in rebuilt:
            result.extend(_encode(*rebuilt[i]))
        else:
            result.extend(data[original+start:original+end])
    delta = len(result)-original-rows[-1][1]
    result.extend(data[original+rows[-1][1]:])
    struct.pack_into('>I',result,original+size_pos,size+delta)
    for name,(start,pos,length) in directory.items():
        struct.pack_into('>II',result,start+8,pos+(delta if pos>original else 0),
                         length+(delta if name==b'geom' else 0))
    updated = _directory(result)
    columns = updated[b'defn'][1]+rotations
    for name,angles in rotations_out.items():
        for axis,value in enumerate(angles):
            pos = columns+axis*(4+len(names)*4)
            if struct.unpack_from('>I',result,pos)[0]!=len(names):
                raise ValueError('Different rotation layout')
            struct.pack_into('>f',result,pos+4+4*lookup[name],value)
    encoded = bytes(result)
    for label,(_,start,length) in directory.items():
        if label in (b'defn',b'geom'):
            continue
        _,offset,n = updated[label]
        if encoded[offset:offset+n]!=data[start:start+length]:
            raise ValueError('Changed animation layer')
    _,after_names,after,(_,hierarchy,bound) = reader['read_face'](encoded)
    if list(names)!=list(after_names) or not np.array_equal(parents,hierarchy):
        raise ValueError('Changed face hierarchy')
    predicted = rest.copy()
    for key,angles in rotations_out.items():
        predicted[lookup[key],3:6] = angles.astype(np.float32)
    if not np.array_equal(predicted,bound):
        raise ValueError('Changed an unrelated pivot')
    if not np.array_equal(meshes[0].xyz,after[0].xyz):
        raise ValueError('Unexpected face displacement')
    for i,(w,j) in enumerate(after[0].skin):
        target,indices = meshes[0].skin[i]
        if i in rebuilt:
            indices,target = rebuilt[i]
        if not np.array_equal(j,indices) or not np.array_equal(w,np.asarray(target,np.float32)):
            raise ValueError('Wrong skin assignment')
    _,_,_,_,new_rows = _skin(reader,encoded)
    for offset_a,offset_b in [(original+rows[-1][1],updated[b'geom'][1]+new_rows[-1][1])]:
        if data[offset_a:]!=encoded[offset_b:]:
            raise ValueError('Changed shape channels or lower LODs')
    return encoded,dict(source=hashlib.sha256(data).hexdigest(),sha256=hashlib.sha256(encoded).hexdigest(),
                        source_layout=dna.layout_digest(reader,data),layout=dna.layout_digest(reader,encoded),
                        welds=len(rebuilt),shared_bones=len(used),reoriented=sorted(rotations_out),
                        levels=[0],other_skin_rows=len(rows)-len(rebuilt))
