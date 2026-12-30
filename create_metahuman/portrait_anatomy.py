"""Fitted anatomy checks for offline workers. No editor or scene access.

Pass DNA-scoped arrays in centimetres. The contacts section takes 'meshes'
mapping names to {'vertices': (time, vertex, 3), 'faces': (triangle, 3)} and
'pairs' of {'first', 'second', 'relation': 'separate' or 'inside', 'margin_mm'}.
The optional 'continuous' flag uses the installed IPC Toolkit on the exact same
linear segments. An independent native capture summary can be supplied as
'audit'. It remains distinct from those direct geometric tests.

Simulation accepts a verified isolated 'smoke' receipt or 'cages' mapping names
to sampled particle arrays. Graph preparation lives in portrait_anatomy_ue.
No routine here changes a rig, paints an attachment or publishes a model.
"""
from time import perf_counter

if __package__:
    from .portrait_runtime import _check, _identity, _number, _positive, _stats
else:
    from portrait_runtime import _check, _identity, _number, _positive, _stats


def _mesh(part):
    import numpy as np
    x = np.asarray(part['vertices'], dtype=float)
    f = np.asarray(part['faces'])
    _check(x.ndim == 3 and x.shape[-1] == 3 and len(x) and np.isfinite(x).all(),
           'Invalid motion vertices')
    _check(f.ndim == 2 and f.shape[1] == 3 and len(f) and f.dtype.kind in 'iu'
           and f.min() >= 0 and f.max() < x.shape[1], 'Invalid surface indices')
    ids, faces = np.unique(f, return_inverse=True)
    faces = np.ascontiguousarray(faces.reshape(-1, 3), dtype=np.int64)
    x = np.ascontiguousarray(x[:, ids])
    for frame in x:
        a, b, c = frame[faces].transpose(1, 0, 2)
        _check(np.all(np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-12),
               'Degenerate contact triangle')
    return x, faces


def _closed(faces):
    import igl
    import numpy as np
    # Tet boundaries skip interior particles. libigl interprets holes in the
    # index range as isolated vertices unless we compact the boundary first.
    faces = np.unique(faces, return_inverse=True)[1].reshape(-1, 3).astype(np.int64)
    if not igl.is_edge_manifold(faces)[0] or not igl.is_vertex_manifold(faces).all():
        return False
    directed = np.column_stack((faces.ravel(), np.roll(faces, -1, axis=1).ravel()))
    return bool(np.array_equal(np.unique(directed, axis=0), np.unique(directed[:, ::-1], axis=0))
                and len(np.unique(directed, axis=0)) == len(directed))


def _sweep(a, fa, b, fb, margin_mm, ipc):
    """Native two-patch CCD. Tight Inclusion remains the primary gate."""
    import igl
    import numpy as np
    if ipc is None:
        import ipctk as ipc
    vertices = np.concatenate((a, b), axis=1)
    faces = np.vstack((fa, fb + a.shape[1]))
    edges = np.asfortranarray(igl.edges(faces), dtype=np.int32)
    mesh = ipc.CollisionMesh(np.asfortranarray(vertices[0]), edges, np.asfortranarray(faces, dtype=np.int32))
    patches = np.repeat([0, 1], [a.shape[1], b.shape[1]]).astype('i4')
    mesh.can_collide = ipc.make_vertex_patches_filter(patches)
    margin = margin_mm / 10.
    disputed = []
    for frame, (start, end) in enumerate(zip(vertices, vertices[1:])):
        start, end = np.asfortranarray(start), np.asfortranarray(end)
        if ipc.is_step_collision_free(mesh, start, end, margin):
            continue
        alternate = ipc.compute_collision_free_stepsize(
            mesh, start, end, margin, narrow_phase_ccd=ipc.AdditiveCCD())
        disputed.append(dict(start=frame, end=frame + 1, additive_fraction=float(alternate)))
    return dict(intervals=len(vertices) - 1, margin_mm=margin_mm, uncertified=disputed,
                version=str(ipc.__version__), trajectory='linear between sampled vertices')


def _pair(first, second, spec, continuous, ipc):
    import igl
    from igl import predicates
    import numpy as np
    a, f = first
    b, g = second
    relation = spec['relation']
    margin = _number(spec.get('margin_mm', 0.))
    _check(margin >= 0 and relation in ('separate', 'inside'), 'Invalid contact requirement')
    _check(len(a) == len(b), 'Misaligned motion lengths')
    closed_a, closed_b = _closed(f), _closed(g)
    samples = []
    for index, (x, y) in enumerate(zip(a, b)):
        _, hit, _ = predicates.find_intersections(x, f, y, g)
        held = ['crossing'] if len(hit) else []
        # A shell with no crossings can still be fully inside another shell.
        # Only use a signed test on a consistently wound, simple closed surface.
        def contained(points, vertices, faces, closed):
            if not closed or predicates.find_self_intersections(vertices, faces, True)[0]:
                return None
            return int(np.count_nonzero(np.abs(igl.winding_number(vertices, faces, points)) > .5))
        in_b = contained(x, y, g, closed_b)
        in_a = contained(y, x, f, closed_a) if relation == 'separate' else None
        if relation == 'inside':
            if in_b != len(x):
                held.append('containment unverified')
        elif in_a is None or in_b is None:
            held.append('open or self-intersecting volume')
        elif in_b or in_a:
            held.append('embedded surface')
        da = igl.point_mesh_squared_distance(x, y, g)[0]
        db = igl.point_mesh_squared_distance(y, x, f)[0]
        upper = 0. if len(hit) else float(10. * np.sqrt(min(da.min(), db.min())))
        if upper < margin:
            held.append('insufficient clearance')
        samples.append(dict(frame=index, triangle_pairs=len(hit), first=hit[:1].tolist(),
                            first_inside_second=in_b, second_inside_first=in_a,
                            sampled_gap_upper_mm=upper, holds=held))
    proof = _sweep(a, f, b, g, margin, ipc) if continuous and len(a) > 1 else None
    return dict(first=spec['first'], second=spec['second'], samples=samples, ccd=proof,
                margin_verified=bool(proof and not proof['uncertified'] and not any(s['holds'] for s in samples)))


def _contacts(data, dna):
    result = {}
    if 'audit' in data:
        doc = data['audit']
        _check(doc['sha256'] == dna and doc['checked_coverage_sha256'] == data['coverage_sha256'],
               'Different contact geometry or pose coverage')
        required = ('foot', 'hand', 'forearm', 'shoulder', 'jaw')
        _check(set(required) <= doc['articulations'].keys(), 'Incomplete joint evidence')
        groups = {}
        for name, stats in doc['articulations'].items():
            groups[name] = dict(checked=stats['checked'], moving=stats['moved'],
                                additional_contacts=stats['more_intersections'],
                                captured_motion=stats['captured_motion'])
        layers = {}
        for key, frames in doc['layers'].items():
            _check(set(frames) == set(doc['kinds']) and frames, 'Missing pose in atlas sweep')
            worst = max(frames, key=lambda pose: frames[pose]['triangle_pairs'])
            layers[key] = dict(worst_pose=worst, triangle_pairs=frames[worst]['triangle_pairs'],
                               new_pairs_by_pose={k: r['new_pairs'] for k, r in frames.items() if r['new_pairs']})
        result['atlas'] = dict(joints=groups, layers=layers, pose_kinds=doc['kinds'],
                               midpoint_only={k: len(v) for k, v in doc['only_at_midpoint'].items()},
                               continuous_proof=False)
    if 'meshes' in data:
        meshes = {name: _mesh(part) for name, part in data['meshes'].items()}
        checks = []
        for pair in data['pairs']:
            first, second = pair['first'], pair['second']
            _check(first in meshes and second in meshes and first != second, 'Missing distinct contact pair')
            checks.append(_pair(meshes[first], meshes[second], pair,
                                data.get('continuous', False), data.get('ipc')))
        _check(checks, 'No contact pairs supplied')
        result['pairs'] = checks
    _check(result, 'Missing contact observations')
    return result


def _cage(cage):
    """Validate rest topology, native constraints and every deformed tetrahedron."""
    import igl
    import numpy as np
    rest = np.asarray(cage['rest'], dtype=float)
    t = np.asarray(cage['tetrahedra'])
    x = np.asarray(cage['particles'], dtype=float)
    pins = np.asarray(cage['anchors'])
    expected = np.asarray(cage['pin_positions'], dtype=float)
    _check(rest.ndim == 2 and rest.shape[1] == 3 and np.isfinite(rest).all(), 'Invalid rest particles')
    _check(t.ndim == 2 and t.shape[1] == 4 and len(t) and t.dtype.kind in 'iu'
           and t.min() >= 0 and t.max() < len(rest), 'Bad tetrahedron')
    _check(len(np.unique(np.sort(t, axis=1), axis=0)) == len(t), 'Repeated tetrahedron')
    _check(x.ndim == 3 and len(x) >= 2 and x.shape[1:] == rest.shape and np.isfinite(x).all(),
           'Invalid particle motion')
    _check(pins.ndim == 1 and pins.dtype.kind in 'iu' and 0 < len(pins) < len(rest)
           and len(np.unique(pins)) == len(pins) and pins.min() >= 0 and pins.max() < len(rest)
           and expected.shape == (len(x), len(pins), 3) and np.isfinite(expected).all(), 'Missing native pin tracks')
    def volumes(points):
        p = points[t]
        return np.linalg.det(p[:, 1:] - p[:, :1]) / 6.
    reference = volumes(rest)
    _check(np.all(np.abs(reference) > 1e-12), 'Degenerate rest volume')
    boundary = igl.boundary_facets(t.astype('i8'))[0]
    _check(len(boundary) and _closed(boundary), 'Open or inconsistently wound tet boundary')
    density = _positive(cage['density_kg_cm3'])
    mass = np.zeros(len(rest))
    np.add.at(mass, t.ravel(), np.repeat(np.abs(reference) * density / 4., 4))
    _check(np.all(mass > 0), 'Unreferenced particles')
    ratios = np.array([volumes(frame) / reference for frame in x])
    pin_error = 10. * np.linalg.norm(x[:, pins] - expected, axis=2)
    free = np.setdiff1d(np.arange(len(rest)), pins)
    travel = np.linalg.norm(x[:, free] - x[0, free], axis=2) * 10.
    report = dict(particles=len(rest), tetrahedra=len(t), boundary_triangles=len(boundary),
                  mass_kg=float(mass.sum()), minimum_ratio=float(ratios.min()),
                  inversions_by_frame=(ratios <= 0.).sum(axis=1).tolist(),
                  peak_free_travel_mm=float(travel.max()), peak_pin_error_mm=float(pin_error.max()),
                  worst_tetrahedron=list(map(int, np.unravel_index(ratios.argmin(), ratios.shape))))
    if 'particle_mass_kg' in cage:
        stored = np.asarray(cage['particle_mass_kg'], dtype=float)
        _check(stored.shape == mass.shape and np.isfinite(stored).all(), 'Invalid particle masses')
        report['maximum_relative_mass_error'] = float(np.max(np.abs(stored / mass - 1.)))
    if 'refined_particles' in cage:
        refined = np.asarray(cage['refined_particles'], dtype=float)
        _check(refined.shape == x.shape and np.isfinite(refined).all(), 'Mismatched refinement')
        delta = 10. * np.linalg.norm(refined - x, axis=2)
        report['refinement_peak_mm'] = float(delta.max())
        report['over_point_one_mm'] = np.flatnonzero(delta.max(axis=1) > .1).tolist()
    return report


def _simulation(data, dna):
    report = dict(outer_drive_approved=False)
    if 'cages' in data:
        report['cages'] = {key: _cage(cage) for key, cage in data['cages'].items()}
    if 'smoke' in data:
        smoke = data['smoke']
        job = smoke['job']
        _check(job['sha256'] == dna and set(job['targets']) == set(smoke['layers']), 'Mismatched smoke job')
        results = {}
        for key, row in smoke['layers'].items():
            _check(row['frames'] == job['frames'] and row['frames'] >= 2, 'Partial solver trace')
            calibrated = job.get('mass_calibration', {}).get(key)
            if calibrated:
                _check(calibrated['sha256'] == job['packages'][job['targets'][key]], 'Mass calibration mismatch')
            results[key] = dict(frames=row['frames'], inversions=row['inverted_tetrahedra'],
                                passed=bool(row['passed'] and row['min_volume_ratio'] > 0
                                            and not row['inverted_tetrahedra']),
                                pin_error_mm=_number(row['max_pin_error_mm']),
                                solver_ms=_number(row['median_solver_ms']), peak_ms=_number(row['peak_solver_ms']),
                                min_ratio=_number(row['min_volume_ratio']),
                                transient_mass_kg=_positive(calibrated['expected_kg']) if calibrated else None)
        report['isolated'] = results
        if 'muscle' in data:
            muscle = data['muscle']
            _check(muscle['job']['sha256'] == dna and muscle['job']['signature'] == job['signature'],
                   'Muscle graph came from another fit')
            for label, item in muscle['layers'].items():
                _check(label in ('Arm', 'Chest') and item['references']['MuscleFleshAsset'] == job['targets'][label],
                       'Unexpected muscle tet reference')
            report['muscle_setup'] = dict(configured=muscle['configured'], solver_run=muscle['solver_run'],
                                          pending=muscle['pending'])
        if 'coupling' in data:
            coupling = data['coupling']
            trials = []
            for item in coupling['coupled_trials']:
                trials.append(dict(frames=item['frames'], diagnostic_pass=item['diagnostic_pass'],
                                   geometry=item['geometry'], solver_rejections=item['solver_rejections']))
            report['coupling'] = dict(trials=trials, live=coupling['live_coupling'],
                                      holds=coupling['training_holds'])
    _check('isolated' in report or report.get('cages'), 'Missing solver evidence')
    return report


def _deformer(data):
    """Fit a CPU ridge baseline on whole clips. Evaluate every unseen motion.

    Each clip provides features [frames, controls], corrections_mm [frames,V,3]
    relative to skinning, and optional lod_offsets_mm [level,frames,V,3]
    corresponding to the same material points. Measurements are held-out only.
    This benchmark never installs a runtime model.
    """
    import numpy as np
    clips = data['clips']
    train, test = list(data['train']), list(data['holdout'])
    _check(train and test and len(set(train + test)) == len(train + test)
           and set(train + test) == set(clips), 'Use disjoint whole clips')
    _check(data['origin'] in ('synthetic', 'validated_cache'), 'Unvalidated training data')
    if data['origin'] == 'validated_cache':
        _check(data.get('eligibility', {}).get('training_eligible') is True
               and not data['eligibility'].get('training_holds')
               and data['eligibility'].get('dna') == data['dna'], 'Cache not ready for training')
    matrices, targets = {}, {}
    shapes = set()
    for key, item in clips.items():
        x, y = (np.asarray(item[k], dtype=np.float64) for k in ('features', 'corrections_mm'))
        _check(x.ndim == 2 and x.shape[0] and x.shape[1] and np.isfinite(x).all() and
               y.ndim == 3 and y.shape == (len(x), y.shape[1], 3) and y.shape[1] and np.isfinite(y).all(),
               'Invalid motion samples')
        shapes.add((x.shape[1], y.shape[1]))
        matrices[key], targets[key] = x, y
    _check(len(shapes) == 1, 'Changed topology or driver count')
    start = perf_counter()
    x = np.vstack([matrices[k] for k in train])
    y = np.vstack([targets[k] for k in train]).reshape(len(x), -1)
    mean, dev = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-8)
    def design(features):
        return np.column_stack(((features - mean) / dev, np.ones(len(features))))
    a = design(x)
    penalty = np.eye(a.shape[1]) * _positive(data.get('regularization', 1e-4))
    penalty[-1, -1] = 0.
    weights = np.linalg.solve(a.T @ a + penalty, a.T @ y)
    elapsed = perf_counter() - start
    frames = {}
    for key in test:
        prediction, ms = [], []
        for row in matrices[key]:
            tick = perf_counter()
            estimate = design(row[None, :]) @ weights
            ms.append(1000 * (perf_counter() - tick))
            prediction.append(estimate.reshape(-1, 3))
        pred = np.stack(prediction)
        truth = targets[key]
        levels = clips[key].get('lod_offsets_mm', {})
        lod, last = {}, pred
        for level, offset in levels.items():
            offset = np.asarray(offset, dtype=float)
            _check(offset.shape == pred.shape and np.isfinite(offset).all(), 'Unregistered LOD correspondence')
            next_level = pred + offset
            lod[level] = dict(peak_mm=np.linalg.norm(next_level - truth, axis=2).max(axis=1).tolist(),
                              transition_mm=np.linalg.norm(next_level - last, axis=2).max(axis=1).tolist())
            last = next_level
        regions = {}
        for name, ids in data.get('regions', {'all': list(range(truth.shape[1]))}).items():
            selected = np.asarray(ids)
            _check(selected.ndim == 1 and selected.dtype.kind in 'iu' and len(selected)
                   and selected.min() >= 0 and selected.max() < truth.shape[1], 'Invalid region')
            before = np.linalg.norm(truth[:, selected], axis=2)
            after = np.linalg.norm(pred[:, selected] - truth[:, selected], axis=2)
            regions[name] = dict(baseline_peak_mm=before.max(axis=1).tolist(),
                                 peak_mm=after.max(axis=1).tolist(), errors_mm=_stats(after.ravel()),
                                 worse_frames=np.flatnonzero(after.max(axis=1) > before.max(axis=1)).tolist())
        frames[key] = dict(regions=regions, lod=lod, cpu_ms=_stats(ms))
    return dict(model_bytes=sum(v.nbytes for v in (mean, dev, weights)), training_seconds=elapsed,
                training_frames=len(x), held_out=frames, origin=data['origin'], native_ml_deformer=False)


def evaluate(payload):
    """Run only provided, identity-matched geometry, solver or benchmark inputs."""
    dna = payload['dna']
    _identity(dna)
    methods = dict(contacts=lambda d: _contacts(d, dna), simulation=lambda d: _simulation(d, dna),
                   deformer=_deformer)
    report = dict(dna=dna, pending=[key for key in methods if key not in payload])
    for key, method in methods.items():
        if key in payload:
            _check(payload[key]['dna'] == dna, 'Mixed identity in ' + key)
            report[key] = method(payload[key])
    return report
