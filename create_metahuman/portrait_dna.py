"""Fit existing UE PatchBlend response columns and verify whole-rig DNA UV compatibility.

Supply the licensed geometry reader and coefficients from the host. This
module ships no template, neutral head, rig coefficients or landmark arrays
derived from a particular subject.
"""
import hashlib


def parts_from(reader,data):
    tables=reader['layers'](data)
    d=tables['defn']
    for _ in range(4):
        d.vector('u2')
        for _ in range(d.number()):d.vector('u2')
    for _ in range(5):d.names()
    names=d.names()
    g=tables['geom']
    if g.number()!=len(names) or len(names)!=50:raise ValueError('Unexpected DNA layout')
    levels=[{} for _ in range(8)]
    for name in names:
        kind,lod,_=name.split('_')
        end=g.number()+g.at
        levels[int(lod[3:])][kind]=g.columns()
        g.at=end
    return levels

def layout_digest(reader, data):
    """Cover every mesh, UV, topology, binding and shape payload except positions/normals."""
    g=reader['layers'](data)['geom']
    if g.number()!=50:
        raise ValueError('Unexpected Maker mesh count')
    digest=hashlib.sha256()
    for _ in range(50):
        end=g.number()+g.at
        n=len(g.columns())
        start=g.at
        g.columns(2)
        digest.update(n.to_bytes(4,'little'))
        digest.update(g.data[start:g.at])
        g.columns()
        digest.update(g.data[g.at:end])
        g.at=end
    return digest.hexdigest()


def identity(vertices,basis,groups,indices,views, *, revision=None):
    """Adapt measured UE PatchBlend columns to the bounded multi-view worker.

    Keep native centimetres and the calibrated coefficient order outside this
    function. Maker uses a centred face, 170 active modes and a 253-slot vector.
    Each marker here is attached to one measured vertex on the native head.
    """
    import numpy as np
    from scipy.linalg import qr
    from scipy.spatial.transform import Rotation
    if __package__:
        from . import photo_fit_core as core
    else:
        import photo_fit_core as core
    ids=np.asarray(indices)
    if (ids.shape!=(68,) or ids.dtype.kind not in 'iu' or ids.min()<0 or ids.max()>=len(vertices)
            or len(groups)!=len(basis) or len(basis)<170):
        raise ValueError('Expected native coefficient responses and 68 registered vertices')
    if not 2<=len(views)<=5 or views[0]['role']!='primary':
        raise ValueError('Need a primary and one to four independent views')
    pivot=vertices[ids[27]].astype(float)
    eyes=float(np.linalg.norm(vertices[ids[36]]-vertices[ids[45]]))
    if eyes<1.e-5:raise ValueError('Missing neutral eye span')
    axes=np.array([[1.,0,0],[0,0,-1.],[0,-1.,0]])
    neutral=(vertices[ids]-pivot)@axes.T/eyes
    unit=np.where(np.asarray(groups)=='position',.5,2.)/2.5
    response=(basis[:,ids]@axes.T)*(unit/eyes)[:,None,None]
    # Pivoting chooses actual UE columns. No latent model or replacement topology.
    _,_,pivots=qr(response.reshape(len(basis),-1).T,pivoting=True,mode='economic')
    selected=pivots[:170]
    definition=np.zeros((68,6))
    definition[:,0]=np.arange(68)
    definition[:,1]=1.
    v=views[0]
    r=np.asarray([v['right'],v['down'],v['ahead']])
    p=r@(pivot-v['at'])
    if p[2]<=0:raise ValueError('Primary is behind the camera')
    scale=v['focal']/p[2]/1024.
    camera=np.r_[Rotation.from_matrix(r@axes.T).as_euler('xyz'),np.log(eyes*scale),p[:2]*scale]
    targets=[dict(name='V'+str(i+1),target=(np.asarray(c['target'])[list(core.MEDIAPIPE_68)]-512.)/1024.)
             for i,c in enumerate(views)]
    report=core.fit_multiview(neutral,response[selected],definition,targets,np.zeros(253),camera)
    step=np.zeros(len(groups))
    step[selected]=np.asarray(report.pop('coefficients')[:170])*unit[selected]
    report.update(revision=revision,columns=selected.tolist(),vertices=ids.tolist(),basis='UE PatchBlend',
                  max_cm=float(np.linalg.norm(np.einsum('i,ijk->jk',step,basis),axis=1).max()))
    return step,report
