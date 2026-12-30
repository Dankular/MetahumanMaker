"""Fit profile depth while protecting measured projections in every other view.

Foreshortening does not make an interior vertex a landmark. Hard locks remain
fixed in bind space. A vertex observed in one protected silhouette can travel
on that camera ray, pulled back through its own skin transform. Intersections
of multiple measured projections remain fixed. Other unknowns use a harmonic
extension in local XYZ with independent projection, winding and strain bounds.
"""

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, diags, eye, kron
from scipy.sparse.linalg import splu

if __package__:
    from . import portrait_profile_shape as shape
else:
    import portrait_profile_shape as shape


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _basis(base, tri, fixed, views, stations, measured):
    size=len(base)
    locked=np.zeros(size,dtype=bool)
    locked[shape.fit._indices(fixed,size)]=True
    columns=np.zeros((size,3),float)
    count=np.zeros(size,int)
    guards={}
    for role,view in views.items():
        if role=="profile":
            continue
        mask=shape.contour(tri,view)
        if role in measured:
            mask[shape.fit._indices(measured[role],size)]=True
        guards[role]=mask
        count[mask]+=1
        ids=np.flatnonzero(mask & ~locked)
        if ids.size:
            columns[ids]=shape._rays(view,ids)[ids]
    locked |= count>1
    free=np.flatnonzero(~locked)
    n=len(free)
    _require(0<n<=4096,"Need a bounded unprotected region")
    handles=np.unique([s["edge"] for s in stations])
    handles=shape.fit._indices(handles,size)
    rows=np.arange(3*n).reshape(n,3)
    ray=count[free]==1
    idx=rows.copy()
    idx[ray]=rows[ray,:1]
    slots,indices=np.unique(idx.ravel(),return_inverse=True)
    active=np.where(np.isin(free[slots//3],handles))[0]
    _require(0<len(active)<=192,"Unresolved or excessive controls")
    weights=np.ones((n,3))
    weights[ray]=columns[free[ray]]
    basis=csr_matrix((weights.ravel(),(rows.ravel(),indices.ravel())),shape=(3*n,len(slots)))
    local=tri[~locked[tri].all(1)]
    pairs=local[:,[0,1,1,2,2,0]].reshape(-1,2)
    a,b=np.unique(np.sort(pairs,axis=1),axis=0).T
    lengths=np.linalg.norm(base[b]-base[a],axis=1)
    _require(lengths.min()>1.e-8,"Degenerate surface")
    adj=csr_matrix((np.tile(1/lengths,2),(np.r_[a,b],np.r_[b,a])),shape=(size,size))
    lap=diags(adj.sum(1).A.ravel())-adj
    mesh=kron(lap[free][:,free],eye(3),format="csr")
    reduced=basis.T@mesh@basis
    passive=np.setdiff1d(np.arange(len(slots)),active)
    blend=np.zeros((len(slots),len(active)))
    blend[active]=np.eye(len(active))
    if len(passive):
        stiffness=(reduced[passive][:,passive]+1.e-8*eye(len(passive))).tocsc()
        blend[passive]=splu(stiffness).solve(-reduced[passive][:,active].toarray())
    extension=(basis@blend).reshape(n,3,-1)
    return free,extension,local,a,b,guards


def _length_cuts(coeff,offset,limit,slope,x):
    """Support planes for ||offset + coeff x|| <= limit + slope x."""
    move=np.einsum("ijk,k->ij",coeff,x)
    moved=move+offset
    length=np.linalg.norm(moved,axis=1)
    bound=limit if slope is None else limit+slope@x
    excess=(length-bound)/np.maximum(limit,1.e-9)
    bad=np.flatnonzero(excess>0.001)
    if not bad.size:
        return None
    if bad.size>48:
        bad=bad[np.argsort(-excess[bad],kind="stable")[:48]]
    normal=moved[bad]/length[bad,None]
    table=np.einsum("ij,ijk->ik",normal,coeff[bad])
    if slope is not None:
        table-=slope[bad]
    rhs=limit[bad]-np.sum(normal*offset[bad],axis=1)
    return table,rhs


def _field_projection(view,free,extension):
    return np.einsum("nij,njk->nik",view["linear"][free],extension)


def solve(vertices,triangles,fixed,views,stations,*,measured,width,maximum_cm=0.45,support_px=5.,releases=()):
    """Return a local bind-space displacement. The host supplies disjoint holdouts for verification."""
    base=shape.fit._array(vertices)
    m=len(base)
    tri=shape.fit._indices(triangles,m)
    _require(set(views)=={"primary","support","profile","oblique"} and "primary" in measured
             and set(measured)<=set(views)-{"profile"} and len(measured["primary"])>0,
             "Missing registered controls")
    _require(base.shape==(m,3) and tri.shape==(len(tri),3) and len(fixed) and len(stations)>=3
             and 0<maximum_cm<=0.45 and 0<support_px<=5. and 0<width<=4096, "Invalid profile problem")
    all_views=list(views.items())+[("profile",v) for v in releases]
    for role,v in all_views:
        _require(v["camera"]["role"]==role,"Different registered camera")
        shape.fit._array(v["xyz"],base.shape)
        shape.fit._array(v["linear"],(m,3,3))
    free,ext,local,a,b,_=_basis(base,tri,fixed,views,stations,measured)
    n=ext.shape[2]
    gains=np.zeros((len(stations),n))
    for j in range(3):
        vector=np.zeros_like(base)
        vector[free,j]=1.
        gains+=shape._derivatives(views["profile"],stations,vector,free,width)@ext[:,j,:]
    targets=np.abs([s["error_px"] for s in stations])
    tables=[gains,-gains]
    limits=[targets,np.zeros(len(stations))]
    address=np.full(m,len(free),dtype=int)
    address[free]=np.arange(len(free))
    balls=[(ext,np.zeros((len(free),3)),np.full(len(free),0.995*maximum_cm),None)]

    def strain(xyz,field,prior):
        extended=np.concatenate([field,np.zeros((1,3,n))])
        diff=extended[address[b]]-extended[address[a]]
        old=prior[b]-prior[a]
        lengths=np.linalg.norm(xyz[b]-xyz[a],axis=1)
        bound=np.maximum(.212*lengths,np.linalg.norm(old,axis=1))
        balls.append((diff,old,bound,None))

    strain(base,ext,np.zeros_like(base))
    for role,v in all_views:
        coeff=_field_projection(v,free,ext)
        strain(v["xyz"],coeff,np.zeros_like(base))
        prior=v.get("offset_cm")
        if prior is not None:
            strain(v["xyz"]-prior,coeff,prior)
        if role=="profile":
            continue
        determinant,normal=shape._windings(local,v)
        extended=np.concatenate([coeff,np.zeros((1,3,n))])
        winding=np.einsum("ijk,ijkn->in",normal,extended[address[local]])
        allowed=.62*abs(determinant)
        important=np.sum(np.abs(winding),axis=1)*maximum_cm>allowed
        tables.append((-np.sign(determinant)[:,None]*winding)[important])
        limits.append(allowed[important])
        cam=v["camera"]
        axes=shape.fit._axes(cam)
        rows=(v["xyz"][free]-cam["at"])@axes.T
        z=rows[:,2]
        _require(np.all(z>0),"Hidden behind camera")
        motion=np.einsum("ij,njk->nik",axes,coeff)/z[:,None,None]
        jac=cam["focal"]*(motion[:,:2,:]-(rows[:,:2]/z[:,None])[:,:,None]*motion[:,2:3,:])
        bound=np.full(len(free),.995*support_px)
        balls.append((jac,np.zeros((len(free),2)),bound,bound[:,None]*motion[:,2,:]))
    # First maximize the worst supported station, then reward the remaining
    # measured rows without allowing any target to move in the opposite direction.
    responding=np.linalg.norm(gains,axis=1)>1.e-8
    _require(responding.any(),"No profile response")
    cost=np.r_[-gains.sum(0),-float(len(stations))]
    matrix=np.column_stack([-gains[responding],np.ones(responding.sum())])
    rhs=np.zeros(len(matrix))
    for _ in range(48):
        addition=np.vstack(tables)
        matrix=np.vstack([matrix,np.column_stack([addition,np.zeros(len(addition))])])
        rhs=np.concatenate([rhs,*limits])
        sol=linprog(cost,A_ub=matrix,b_ub=rhs,bounds=[(-maximum_cm,maximum_cm)]*n+[(0.,None)])
        _require(sol.success,"No admissible profile motion")
        x=sol.x[:-1]
        tables,limits=[],[]
        for ball in balls:
            cut=_length_cuts(*ball,x)
            if cut is not None:
                tables.append(cut[0])
                limits.append(cut[1])
        if not tables:
            break
    else:
        raise ValueError("Surface bounds did not converge")
    _require(np.max(gains@x)>.25,"Below optical resolution")
    result=np.zeros_like(base)
    result[free]=np.einsum("ijk,k->ij",ext,x)
    return result


def verify(vertices,triangles,delta,fixed,views,*,measured,support_px=5.,maximum_cm=.45):
    """Audit the quantized result with the original protected poses and contours."""
    base=shape.fit._array(vertices)
    step=shape.fit._array(delta,base.shape)
    tri=shape.fit._indices(triangles,len(base))
    _require(set(views)=={"primary","support","profile","oblique"} and "primary" in measured
             and len(measured["primary"])>0 and 0<support_px<=5. and 0<maximum_cm<=.45,
             "Missing registered controls")
    _require(len(fixed) and not step[shape.fit._indices(fixed,len(base))].any()
             and np.max(np.linalg.norm(step,axis=1))<=maximum_cm,
             "Changed protected vertices or excessive travel")
    results={}
    for name,v in views.items():
        xyz=v["xyz"]
        displacement=shape._effect(v,step)
        before=shape.fit.project(xyz,v["camera"])
        after=shape.fit.project(xyz+displacement,v["camera"])
        shift=np.linalg.norm(after-before,axis=1)
        det,_=shape._windings(tri,v)
        moved,_=shape._windings(tri,v,step)
        changes=int(np.count_nonzero(np.sign(det)!=np.sign(moved)))
        outline=float(shift[shape.contour(tri,v)].max(initial=0.))
        sample=0.
        if name in measured:
            sample=float(shift[shape.fit._indices(measured[name],len(base))].max(initial=0.))
        guard=shape.fit._mesh_guard(xyz,displacement,tri)
        _require(guard["tested"] and not guard.get("blocked"),"Strained jaw in "+name)
        if name!="profile":
            _require(changes==0 and outline<=.001 and sample<=.001 and shift.max()<=support_px,
                     f"Changed {name} gate: {changes} flips, outline {outline}, measured {sample}, max {shift.max()}")
        results[name]=dict(winding_changes=changes,contour_px=outline,protected_px=sample,
                           surface_px=float(shift.max()),mesh=guard)
    return results
