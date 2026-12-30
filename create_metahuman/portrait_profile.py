"""Independent, side-aware registration for a square head crop.

Inputs are a neutral MetaHuman LOD0 in native Y-up centimetres, the installed
identity-template table, and measured crop coordinates. No jaw, chin, throat
or neck samples enter the camera solution. The returned axes use Unreal world
order (lateral, forward, up), with focal scaled to the 1024 reference gate.
"""
import numpy as np
from scipy.optimize import least_squares


FIT = ("Ear", "Ear2", "EyeCornerOuter", "tip", "LipCorner")
HOLD = ("Ear4", "pupil", "lipSeam")


def _array(value, shape):
    a = np.asarray(value, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError("Invalid registration array")
    return a


def side(landmarks, yaw, *, mirrored, expected=None):
    """Report anatomical side from signed head turn and visible foreshortening.

    Pass continuous detector pixel coordinates. A mirror flag is mandatory.
    A reversed photo cannot be disambiguated just from its facial features.
    Frontal or contradictory evidence has no reliable near side.
    """
    if type(mirrored) is not bool or expected not in (None, "L", "R"):
        raise ValueError("Supply verified mirror state and anatomical side if known")
    p = _array(landmarks, (478, 2))
    if not np.isfinite(yaw) or not 12. <= abs(yaw) <= 100.:
        raise ValueError("Ambiguous head turn")
    a, b = p[33], p[263]
    axis = b-a
    if np.linalg.norm(axis) < 12. or abs(axis[0]) < .5*np.linalg.norm(axis):
        raise ValueError("Unresolved or excessively rolled canthi")
    if axis[0] < 0:
        axis = -axis
    displacement = float((p[1]-(a+b)/2)@axis/(axis@axis))
    sign = -1 if mirrored else 1
    if abs(displacement) < .1 or yaw*displacement <= 0:
        raise ValueError("Nose and head turn disagree")
    anatomical = "R" if sign*displacement > 0 else "L"
    if expected is not None and anatomical != expected:
        raise ValueError("Annotated side disagrees with visible anatomy")
    return anatomical


def surface(vertices, joints, template, anatomical):
    """Replace cartilage and lip-corner pivots by native surface locations.

    Ear2 and Ear4 denote superior and inferior poles of the photographed
    outer rim. Select both in anatomy space before looking at any pixels.
    The eye centre and lip seam are approximate, held-out checks only.
    """
    if anatomical not in ("L", "R"):
        raise ValueError("Missing anatomical side")
    xyz = np.asarray(vertices, float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite Y-up head vertices")
    suffix = "_" + anatomical.lower()

    def get(label, field):
        entry = template[label+suffix]
        ids = np.asarray(entry[field])
        # UE omits the mesh field on its mouth-corner points.
        mesh = entry.get("mesh", "head_lod0_mesh" if label == "pt_mouth_corner" else None)
        if (mesh != "head_lod0_mesh" or ids.dtype.kind not in "iu" or not ids.size
                or ids.min() < 0 or ids.max() >= len(xyz)):
            raise ValueError("Incompatible identity-template feature")
        return xyz[ids]

    helix = get("crv_ear_outer_helix", "vIDs")
    sign = 1 if anatomical == "L" else -1
    if (helix.ndim != 2 or len(helix) < 3 or np.ptp(helix[:, 1]) <= 0
            or np.any(sign*helix[:, 0] <= 0)):
        raise ValueError("Invalid or contralateral outer ear")
    anchors = dict(Ear=joints[anatomical+"_Ear"], Ear2=helix[helix[:, 1].argmax()],
                   Ear4=helix[helix[:, 1].argmin()],
                   EyeCornerOuter=get("pt_eye_corner_outer", "vID"),
                   LipCorner=get("pt_mouth_corner", "vID"), tip=xyz[xyz[:, 2].argmax()],
                   pupil=_array(joints[anatomical+"_Eye"], (3,)) + [0., 0., 1.22],
                   lipSeam=.5*(_array(joints["C_LipUpper"], (3,))
                               + _array(joints["C_LipLower"], (3,))) + [0., 0., .6])
    if any(sign*_array(anchors[k], (3,))[0] <= 0 for k in ("Ear", "EyeCornerOuter", "LipCorner", "pupil")):
        raise ValueError("Inconsistent anatomical side")
    return {k: _array(v, (3,))[[0, 2, 1]] for k, v in anchors.items()}


def _camera(x, pivot, width):
    yaw, pitch, roll = np.radians(x[:3])
    scale, u, v, f = x[3:]
    right = np.array([np.cos(yaw), np.sin(yaw), 0.])
    ahead = np.array([np.sin(yaw)*np.cos(pitch), -np.cos(yaw)*np.cos(pitch), np.sin(pitch)])
    down = np.cross(right, ahead)
    right, down = right*np.cos(roll)-down*np.sin(roll), right*np.sin(roll)+down*np.cos(roll)
    at = pivot-(ahead*f + right*(u-width/2) + down*(v-width/2))/scale
    axes = np.stack([right, down, ahead])
    return at, axes


def register(vertices, joints, template, observations, landmarks, *, yaw, roll, width,
             focal, mirrored, expected=None):
    """Fit five predeclared features. Validate all three held-out points separately.

    observations maps each of FIT + HOLD to (x, y, sigma) in the unscaled
    square crop. Lateral origin is at the left edge, not the first pixel
    centre. All outputs refer to the unmirrored crop. The focal prior must
    be independent of the contour being evaluated. A failed gate returns its
    reasons and the measured proposal for diagnostics, never an approved fit.
    """
    anatomical = side(landmarks, yaw, mirrored=mirrored, expected=expected)
    if not np.isfinite([width, focal, roll]).all() or width <= 0 or focal <= 0 or abs(roll) >= 90:
        raise ValueError("Invalid camera prior")
    labels = FIT + HOLD
    samples = _array([observations[k] for k in labels], (len(labels), 3)).copy()
    if np.any(samples[:, :2] < 0) or np.any(samples[:, :2] >= width) or np.any(samples[:, 2] <= 0):
        raise ValueError("Invalid crop annotations")
    if mirrored:
        samples[:, 0] = width - samples[:, 0]
        roll = -roll
    model = surface(vertices, joints, template, anatomical)
    xyz = np.stack([model[k] for k in labels])
    # Use only the training subset even for centring, initialization and scale.
    n = len(FIT)
    pivot = xyz[:n].mean(axis=0)
    if np.linalg.matrix_rank(samples[:n, :2]-samples[:n, :2].mean(0)) < 2:
        raise ValueError("Degenerate image anchors")
    sign = 1 if anatomical == "R" else -1
    seed = [sign*73., 0., roll, width/30., *samples[:n, :2].mean(0), focal]
    lower = [min(sign*50., sign*106.), -36., -90., width/48., 0., 0., focal*.5]
    upper = [max(sign*50., sign*106.), 36., 90., width/19., width, width, focal*1.6]

    def error(x, count):
        at, axes = _camera(x, pivot, width)
        q = (xyz[:count]-at)@axes.T
        if np.any(q[:, 2] <= 0):
            raise ValueError("Anchor behind camera")
        return width*.5 + q[:, :2]*(x[6]/q[:, 2:]) - samples[:count, :2]

    def loss(x):
        return np.r_[(error(x, n)/samples[:n, 2:]).ravel(), 3*(x[6]/focal-1.), x[1]/20.]

    solve = least_squares(loss, seed, bounds=(lower, upper), loss="soft_l1")
    x = solve.x
    at, axes = _camera(x, pivot, width)
    errs = error(x, len(labels))
    failures, rows = [], {}
    if not solve.success or np.linalg.matrix_rank(solve.jac[:2*n]) < len(seed):
        failures.append("unstable solve")
    if np.any(solve.active_mask):
        failures.append("camera reached a bound")
    for i, key in enumerate(labels):
        distance = float(np.linalg.norm(errs[i]))
        uncertainty = float(samples[i, 2])
        rows[key] = dict(held_out=i >= n, error_px=errs[i].tolist(),
                         radial_px=distance, sigma_px=uncertainty)
        if distance > 2*uncertainty:
            failures.append(key)
    camera = dict(role="profile", angles=x[:3].tolist(), at=at.tolist(), right=axes[0].tolist(),
                  down=axes[1].tolist(), ahead=axes[2].tolist(), f=float(x[6]),
                  focal=float(x[6]*1024/width), centre=[width/2., width/2.])
    return dict(side=anatomical, mirrored_input=mirrored, camera=camera, anchors=rows,
                failures=failures, registration_supported=not failures, contour_approved=False)
