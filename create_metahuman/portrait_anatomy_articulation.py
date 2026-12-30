"""Numerical, non-destructive registration of rigid hip anatomy.

All distances in the fitting inputs are cm. Each side supplies a femur (v, f),
a socket mapping of pelvic bone names to (v, f), joint_cm and knee_cm. Motion
is a sequence of rest-to-world matrices for the femur and pelvis. The caller
supplies explicit paths so independent poses never get swept into one another.

Only the selected joint pairs are certified here. The caller must measure
adjacent soft-tissue and skeletal contacts before using the proposal.
"""
if __package__:
    from . import portrait_anatomy as anatomy
else:
    import portrait_anatomy as anatomy


def _point(value):
    import numpy as np
    data = np.asarray(value, float)
    anatomy._check(data.shape == (3,) and np.isfinite(data).all(), 'Invalid landmark')
    return data


def _head(vertices, joint, radius, loss):
    """Estimate the ball centre independently of the rig pivot."""
    import numpy as np
    from scipy.optimize import least_squares
    samples = vertices[np.linalg.norm(vertices - joint, axis=1) < radius]
    anatomy._check(len(samples) > 4 and np.linalg.matrix_rank(samples - samples.mean(0)) == 3,
                   'Insufficient independent samples around the femoral head')
    residual = lambda x: np.linalg.norm(samples - x[:3], axis=1) - x[3]
    guess = np.median(np.linalg.norm(samples - joint, axis=1))
    result = least_squares(residual, np.r_[joint, guess], loss='soft_l1', f_scale=loss)
    centre = result.x[:3]
    size = float(np.median(np.linalg.norm(samples - centre, axis=1)))
    anatomy._check(result.success and np.linalg.norm(centre - joint) < radius
                   and 0. < size < radius, 'Ball centre outside the fit support')
    return centre, size, dict(samples=len(samples), radius_cm=size, centre_cm=centre.tolist(),
                              median_residual_mm=float(np.median(np.abs(result.fun))) * 10.,
                              offset_mm=float(np.linalg.norm(centre - joint) * 10.))


def _quality(before, after, f, area_change, min_cos):
    import numpy as np
    from igl import predicates
    def normals(x):
        a, b, c = x[f].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        size = np.linalg.norm(normal, axis=1)
        anatomy._check(size.min() > 0., 'Collapsed triangle')
        return normal / size[:, None], size
    a, x = normals(before)
    b, y = normals(after)
    ratio = y / x
    cosine = float((a * b).sum(1).min())
    anatomy._check(np.max(abs(ratio - 1.)) <= area_change and cosine > min_cos,
                   'Joint correction exceeds triangle area or orientation bounds')
    anatomy._check(not predicates.find_self_intersections(after, f, True)[0],
                   'Joint correction introduced a fold')
    return dict(area_min=float(ratio.min()), area_max=float(ratio.max()), normal_min=cosine,
                max_shift_mm=float(np.linalg.norm(after - before, axis=1).max() * 10.))


def fit_hips(sides, *, support_radius_cm, loss_scale_cm, socket_dilation,
             max_area_change, min_normal_cos):
    """Return candidate surfaces and their independent, per-side shape checks.

    The centre follows the fitted pivot, the distal end stays at the knee.
    A shared compact radial field moves the two sets of pelvic parts. Neither
    side borrows the other's measurements. Limit changes by triangle area,
    orientation and self-contact. Keep each vertex index stable.
    """
    import numpy as np
    import igl
    args = [support_radius_cm, loss_scale_cm, socket_dilation, max_area_change, min_normal_cos]
    anatomy._check(len(sides) in (1, 2) and np.isfinite(args).all() and support_radius_cm > 0.
                   and loss_scale_cm > 0. and socket_dilation >= 0. and 0. < max_area_change < 1.
                   and 0. <= min_normal_cos < 1., 'Invalid joint fit controls')
    def solid(pair):
        x, f = anatomy._solid(pair)
        anatomy._check(len(x) == len(pair[0]), 'Unreferenced joint vertices')
        return x, f
    initial, fields, metrics = {}, [], {}
    for key, side in sides.items():
        joint, knee = _point(side['joint_cm']), _point(side['knee_cm'])
        v, f = solid(side['femur'])
        socket = {k: solid(pair) for k, pair in side['socket'].items()}
        anatomy._check(socket and 'femur' not in socket, 'Missing or ambiguous pelvic components')
        centre, radius, metrics[key] = _head(v, joint, support_radius_cm, loss_scale_cm)
        length = np.linalg.norm(knee - centre)
        anatomy._check(length > 2. * radius, 'Invalid knee position')
        fields.append((centre, joint - centre, length / 2.))
        along = (v - centre) @ ((knee - centre) / length)
        t = np.clip((along - radius) / (length - 2. * radius), 0., 1.)
        initial[key] = (joint, radius, socket, v, f, v + np.outer(1. - t, joint - centre))
    result = {}
    for key, (joint, radius, socket, v, f, head) in initial.items():
        shifted, quality = {}, {}
        for name, (x, g) in socket.items():
            y = x.copy()
            for centre, delta, support in fields:
                w = np.maximum(0., 1. - ((x - centre)**2).sum(1) / support**2)**3
                y += w[:, None] * delta
            shifted[name] = (y, g)
        nearest = min(float(igl.point_mesh_squared_distance(joint[None], y, g)[0][0])**.5
                      for y, g in shifted.values())
        scale = min(1., nearest / radius)
        blend = np.clip(2. - np.linalg.norm(head - joint, axis=1) / radius, 0., 1.)
        head = head + (1. - scale) * blend[:, None] * (joint - head)
        quality['femur'] = _quality(v, head, f, max_area_change, min_normal_cos)
        for name, (y, g) in shifted.items():
            blend = np.clip((3. - np.linalg.norm(y - joint, axis=1) / radius) / 2., 0., 1.)
            y += socket_dilation * blend[:, None] * (y - joint)
            quality[name] = _quality(socket[name][0], y, g, max_area_change, min_normal_cos)
        metrics[key].update(quality=quality, radius_scale=scale, socket_radius_cm=nearest)
        result[key] = dict(femur=(head, f), socket=shifted)
    return result, metrics


def _moving(mesh, matrices, count):
    import numpy as np
    x, f = mesh
    t = np.asarray(matrices, float)
    anatomy._check(t.shape == (count, 4, 4) and np.isfinite(t).all()
                   and (np.linalg.det(t[:, :3, :3]) > 0.).all()
                   and np.allclose(t[:, 3], [0., 0., 0., 1.]), 'Invalid joint transforms')
    return np.ascontiguousarray(x @ t[:, :3, :3].transpose(0, 2, 1) + t[:, None, :3, 3]), f


def check_hips(sides, fitted, *, names, paths, margin_mm, ipc=None):
    """Test discrete solids and the explicit piecewise-linear transitions."""
    import numpy as np
    paths = [list(seq) for seq in paths]
    anatomy._check(set(sides) == set(fitted) and names and len(set(names)) == len(names)
                   and all(len(path) >= 2 and len(path) == len(set(path)) for path in paths)
                   and set(names) == {n for path in paths for n in path}, 'Incomplete joint motion')
    routes = [[names.index(n) for n in path] for path in paths]
    report = {}
    for key, side in sides.items():
        candidate = fitted[key]
        anatomy._check(set(side['socket']) == set(candidate['socket']) and candidate['socket'],
                       'Incomplete socket')
        checks = report[key] = {}
        for name, original in side['socket'].items():
            spec = dict(first='femur', second=name, relation='separate', margin_mm=margin_mm)
            row = checks[name] = {}
            for tag, femur, pelvis in [('before', side['femur'], original),
                                       ('after', candidate['femur'], candidate['socket'][name])]:
                a, f = _moving(femur, side['femur_to_world'], len(names))
                b, g = _moving(pelvis, side['pelvis_to_world'], len(names))
                samples = anatomy._pair((a, f), (b, g), spec, False, ipc)['samples']
                row[tag] = {n: sample for n, sample in zip(names, samples)}
            row['sweeps'] = [anatomy._sweep(a[ids], f, b[ids], g, margin_mm, ipc) for ids in routes]
            row['verified'] = (not any(q['uncertified'] for q in row['sweeps'])
                               and not any(q['holds'] for q in row['after'].values()))
    return dict(sides=report, paths=paths, margin_mm=margin_mm,
                pairs_verified=bool(report and all(r['verified'] for s in report.values() for r in s.values())))
