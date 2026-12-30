"""Screen-space tests of the *observed* response to a registered field.

The independent variable is sampled on the visible posed UVs. Results concern
the renderer, not intrinsic tissue, and are reported separately for each side,
light component, camera and expression. A no-detection result is not proof of
zero transfer. Only a fixed scalar predictor supports a signed gain estimate.
"""
import numpy as np


def _read(samples):
    a = np.asarray(samples,float)
    if a.ndim!=3 or a.shape[0]!=2 or a.shape[-1]!=3 or not np.isfinite(a).all():
        raise ValueError('Expected paired linear RGB samples')
    return a@[.2126,.7152,.0722]


def _tiles(xy,n):
    p = np.asarray(xy)
    if (p.shape!=(n,2) or not np.issubdtype(p.dtype,np.integer) or (p<0).any() or
            len(np.unique(p,axis=0))!=n):
        raise ValueError('Need unique registered integer pixels')
    tile = p//8
    _,ids = np.unique(tile,axis=0,return_inverse=True)
    return tile.sum(1)%2,ids.ravel()


def _contrast(a,b):
    return 2.*(b-a)/(a+b)


def power_change(source, target, power):
    """Signed predictor for a multiplicative access channel, independent of image samples.

    Compare against a squared-channel hypothesis in a separate call if useful.
    A coefficient alone does not measure the shader exponent in a mixed lobe.
    """
    a,b = (np.asarray(v,float) for v in (source,target))
    if (a.ndim!=1 or a.shape!=b.shape or not np.isfinite([a,b]).all() or
            min(a.min(initial=0),b.min(initial=0))<0. or max(a.max(initial=0),b.max(initial=0))>1.
            or not np.isfinite(power) or power<=0.):
        raise ValueError('Invalid visibility samples or power')
    v,w = a**power,b**power
    return np.divide(2.*(w-v),w+v,out=np.zeros_like(w),where=(w+v)>0.)


def signed(before, after, xy, field, *, black=None):
    """All four pairings must clear both repeat and spatial error.

    Use a scalar field directly. For a vector, learn a local linear projection
    on disjoint 8x8 tiles and score only the other tiles. Swap train/test roles.
    Do not train a response on the same pixels reported as independent support.
    """
    x,y = _read(before),_read(after)
    dark = _read(black) if black is not None else np.zeros_like(x)
    p = np.asarray(field,float)
    if (x.shape!=y.shape or dark.shape!=x.shape or p.ndim not in (1,2)
            or p.shape[0]!=x.shape[1] or not np.isfinite(p).all()
            or (p.ndim==2 and p.shape[1] not in (2,3))):
        raise ValueError('Mismatched field, light or repeat samples')
    folds,tiles = _tiles(xy,len(p))
    # Subtract both endpoints of the measured dark field conservatively.
    # Ignore nonpositive and dark-frame limited cells rather than adding light.
    valid = np.minimum(x.min(0),y.min(0))>dark.max(0)+np.ptp(dark,axis=0)
    folds,tiles,p = folds[valid],tiles[valid],p[valid]
    a,b = x[:,valid]-dark[:,valid],y[:,valid]-dark[:,valid]
    values = np.stack([_contrast(low,high) for low in a for high in b])
    repeat = np.stack([_contrast(*v) for v in (a,b)])
    parts = []
    for k in (0,1):
        test = folds==k
        hold = ~test
        count = int(test.sum())
        n = len(np.unique(tiles[test]))
        row = dict(status='insufficient',samples=count,tiles=n)
        parts.append(row)
        if min(count,int(hold.sum()))<48 or n<6:
            continue
        if p.ndim==2:
            design = p[hold]-p[hold].mean(0)
            if np.linalg.matrix_rank(design)<p.shape[1]:
                continue
            coef = np.linalg.lstsq(design,values[:,hold].mean(0),rcond=None)[0]
            row['train_weights'] = coef.tolist()
            score = p[test]@coef
        else:
            score = p[test].copy()
        score -= score.mean()
        area = score@score
        if area<1.e-16:
            continue
        pair = values[:,test]@score/area
        noise = float(np.abs(repeat[:,test]@score/area).max())
        # Aggregate residuals by spatial block, not by isolated pixels.
        slopes = values[:,test]
        residual = slopes-slopes.mean(1,keepdims=True)-pair[:,None]*score
        errors = [np.linalg.norm(np.bincount(tiles[test],weights=r*score)) for r in residual]
        se = float(max(errors)*np.sqrt(n/(n-1))/area)
        threshold = max(2.*noise,3.*se)
        status = ('positive' if pair.min()>threshold else
                  'negative' if pair.max()<-threshold else 'within_noise')
        row.update(status=status,gains=pair.tolist(),repeat=noise,cluster_se=se,threshold=threshold,
                   lower=float(pair.min()-threshold),upper=float(pair.max()+threshold))
    signs = {v['status'] for v in parts}
    status = ('insufficient' if 'insufficient' in signs else
              next(iter(signs)) if len(signs)==1 else 'inconsistent')
    return dict(status=status,partitions=parts,samples=len(p),rejected=int((~valid).sum()),
                projection='held_out' if p.ndim==2 else 'fixed')
