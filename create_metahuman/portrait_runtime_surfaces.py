"""Directional skin, strand and silhouette benchmarks for portrait_runtime.

Lengths on input surfaces use centimetres. The checks are deliberately separate
from rendering or any mutation of a skeletal mesh. Only run the optional
PyTorch CPU benchmark when actual held-out samples were supplied.
"""
from time import perf_counter

if __package__:
    from .portrait_runtime import _check, _number, _positive, _stats
else:
    from portrait_runtime import _check, _number, _positive, _stats


def _partition(train, held, frames):
    _check(train and held and len(set(train + held)) == len(train + held)
           and set(held) == set(frames), 'Contaminated or incomplete holdout')


def decoder(data):
    """Measure a compact MLP on unseen clips or verify prior native repeats.

    Each entry in samples maps a frame ID to a region dictionary containing
    (features, native_rgb, repeated_rgb) arrays. RGB values are unit range.
    Fold definitions select complete disjoint frames, never random pixels.
    """
    if 'audit' in data:
        doc = data['audit']
        _check(doc['inputs']['dna'] == data['dna'] and doc['folds'], 'Stale decoder analysis')
        folds = doc['folds']
        native_gpu_ms = doc.get('native_gpu_ms')
    else:
        import numpy as np
        import torch
        samples = data['samples']
        folds = {}
        native_gpu_ms = None
        steps = data.get('steps', 420)
        _check(isinstance(steps, int) and steps > 0 and data['folds'], 'Missing decoder training plan')
        for label, split in data['folds'].items():
            train, test = split['train'], split['holdout']
            _partition(train, test, test)
            _check(set(train + test) <= samples.keys(), 'Unknown decoder frame')
            regions = set(samples[train[0]])
            features = {}
            for key in train + test:
                _check(regions and set(samples[key]) == regions, 'Missing holdout region')
                for name, row in samples[key].items():
                    x, rgb, repeat = (np.array(r, dtype=np.float32) for r in row)
                    _check(x.ndim == 2 and len(x) and len(x.T) and rgb.shape == repeat.shape == (len(x), 3)
                           and all(np.isfinite(v).all() for v in (x, rgb, repeat))
                           and all(v.min() >= 0 and v.max() <= 1 for v in (rgb, repeat)), 'Invalid decoder samples')
                    features[key, name] = tuple(torch.from_numpy(v) for v in (x, rgb, repeat))
            pairs = [features[key, name] for key in train for name in sorted(regions)]
            x, y = [torch.cat([pair[k] for pair in pairs]) for k in (0, 1)]
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(3101)
                model = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 24), torch.nn.SiLU(),
                                            torch.nn.Linear(24, 24), torch.nn.SiLU(),
                                            torch.nn.Linear(24, 3), torch.nn.Sigmoid()).cpu()
                optimizer = torch.optim.Adam(model.parameters(), lr=.003)
                start = perf_counter()
                for _ in range(steps):
                    index = torch.randint(len(x), (min(len(x), 512),))
                    optimizer.zero_grad(set_to_none=True)
                    loss = torch.nn.functional.mse_loss(model(x[index]), y[index])
                    loss.backward()
                    optimizer.step()
                elapsed = perf_counter() - start
            cost = dict(seconds=elapsed, steps=steps, samples=len(x),
                        weights_bytes=sum(p.numel() * p.element_size() for p in model.parameters()),
                        train_xy_bytes=(x.numel() + y.numel()) * 4)
            results = {}
            with torch.inference_mode():
                for key in test:
                    result = results[key] = {}
                    for region in sorted(regions):
                        features_in, truth, repeat = features[key, region]
                        start = perf_counter()
                        prediction = model(features_in)
                        elapsed = 1000 * (perf_counter() - start)
                        def rmse(a):
                            return 255 * float(torch.sqrt(torch.mean((a - truth) ** 2)))
                        result[region] = dict(pixels=len(truth), rmse=rmse(prediction),
                                              repeat_rmse=rmse(repeat), cpu_ms=elapsed)
            folds[label] = dict(train=train, holdout=test, results=results, cost=cost)
    output = {}
    for key, fold in folds.items():
        _partition(fold['train'], fold['holdout'], fold['results'])
        regressions = {}
        for frame, results in fold['results'].items():
            _check(results, 'Empty decoder region set')
            regressions[frame] = [r for r, v in results.items()
                                  if _number(v['rmse']) > _number(v['repeat_rmse'])]
        output[key] = dict(outside_repeat=regressions, cost=fold['cost'], results=fold['results'])
    return dict(folds=output, native_gpu_ms=native_gpu_ms, native_replacement=False)


def _geometry(mesh):
    import numpy as np
    x = np.asarray(mesh['vertices'], dtype=float)
    f = np.asarray(mesh['faces'])
    _check(x.ndim == 3 and len(x) and x.shape[2] == 3 and np.isfinite(x).all()
           and f.ndim == 2 and len(f) and f.shape[1] == 3 and f.dtype.kind in 'iu'
           and f.min() >= 0 and f.max() < x.shape[1], 'Bad animated mesh')
    return x, np.ascontiguousarray(f, dtype=np.int64)


def extend_vellus(mesh, target_per_cm2, length_mm, seed):
    """Add only missing strands in labeled triangles. Follow rigged vertices.

    Each face is labeled once. Empty labels are protected. Prior strand roots
    are supplied as integer triangle indices. Returned arrays stay in memory.
    """
    import numpy as np
    vertices, faces = _geometry(mesh)
    labels = np.asarray(mesh['labels'])
    prior = np.asarray(mesh.get('root_faces', []))
    _check(labels.shape == (len(faces),) and prior.ndim == 1
           and (not prior.size or (prior.dtype.kind in 'iu' and prior.min() >= 0 and prior.max() < len(faces))),
           'Invalid root labels or existing roots')
    rest = vertices[0, faces]
    areas = np.linalg.norm(np.cross(rest[:, 1] - rest[:, 0], rest[:, 2] - rest[:, 0]), axis=1) / 2.
    rng = np.random.default_rng(seed)
    triangles, region = [], []
    counts = np.bincount(prior.astype(int), minlength=len(faces))
    for key, density in sorted(target_per_cm2.items()):
        selected = np.flatnonzero(labels == key)
        _check(key and len(selected) and np.all(areas[selected] > 1e-10), 'Invalid growth region')
        # Per-triangle expected counts preserve holes and any existing dense patches.
        expected = np.maximum(areas[selected] * _positive(density) - counts[selected], 0.)
        extra = np.floor(expected + rng.random(len(selected))).astype(int)
        indexes = np.repeat(selected, extra)
        triangles.extend(indexes)
        region.extend([key] * len(indexes))
    roots = np.array(triangles, dtype=int)
    bary = rng.dirichlet([1., 1., 1.], size=len(roots))
    lengths = rng.uniform(.75, 1.25, len(roots)) * _positive(length_mm) / 10.
    curves = []
    for frame in vertices:
        t = frame[faces[roots]]
        points = np.einsum('ij,ijk->ik', bary, t)
        tangent = t[:, 1] - t[:, 0]
        normal = np.cross(tangent, t[:, 2] - t[:, 0])
        magnitudes = np.linalg.norm(normal, axis=1, keepdims=True)
        _check((magnitudes > 1e-10).all(), 'Collapsed grow triangle')
        normal /= magnitudes
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        curves.append(np.stack([points + lengths[:, None] * (u * normal + .23 * u ** 2 * tangent)
                                for u in (0., .33, .67, 1.)], axis=1))
    return dict(points=np.stack(curves), triangles=roots, barycentric=bary, region=region)


def vellus(data):
    report = {}
    if 'checks' in data:
        check, stage = data['checks'], data['stage']
        _check(check['sha256'] == data['dna'] == stage['sha256'] and
               check['abc_sha256'] == stage['abc_sha256'] and stage['stage'], 'Stale strand evidence')
        regions = [side + '_' + area for side in 'LR' for area in ('cheek', 'jaw', 'ear')]
        _check(check['poses'] and check['projected_edges'], 'No pose coverage')
        coverage = {}
        for key in regions:
            seen = [view for view, row in check['projected_edges'].items() if row[key]['unoccluded'] > 0]
            outline = [view for view in seen if check['projected_edges'][view][key]['beyond_face'] > 0]
            hit = [pose for pose, row in check['poses'].items() if row[key]['crossing_curves']]
            coverage[key] = dict(visible_views=seen, silhouette_views=outline, intersecting_poses=hit)
        report.update(native_strands=sum(g['num_curves'] for g in stage['groups']), coverage=coverage)
    if 'mesh' in data:
        import numpy as np
        added = extend_vellus(data['mesh'], data['target_per_cm2'], data['length_mm'], data['seed'])
        points = added['points']
        report.update(added={k: added['region'].count(k) for k in data['target_per_cm2']},
                      motion_frames=len(points), curve_bytes=points.nbytes,
                      max_length_mm=float(np.linalg.norm(np.diff(points, axis=2), axis=-1).sum(axis=2).max(initial=0.) * 10))
    _check(report, 'Missing groom')
    report['native_lighting_verified'] = False
    return report


def subdivide(mesh):
    """A one-level deformable Loop follower with a linear, pinned exterior.

    Re-evaluate the *same* interpolation on each posed surface. Both endpoints
    and new midpoints at open patch seams stay on the original boundary.
    """
    import igl
    import numpy as np
    x, f = _geometry(mesh)
    weights = np.asarray(mesh['weights'], dtype=float)
    _check(weights.shape == (x.shape[1],) and np.isfinite(weights).all()
           and weights.min() >= 0. and weights.max() <= 1., 'Invalid regional smoothing weights')
    _check(igl.is_edge_manifold(f)[0] and igl.is_vertex_manifold(f).all(), 'Nonmanifold input')
    w, topology = igl.upsample(weights[:, None], f)
    boundary = np.unique(igl.boundary_facets(topology)[0])
    w[boundary] = 0.
    positions, elapsed, gaps, change, flipped = [], [], [], [], []
    for pose in x:
        start = perf_counter()
        linear, first = igl.upsample(pose, f)
        smooth, second = igl.loop(pose, f)
        _check(np.array_equal(first, topology) and np.array_equal(second, topology),
               'Different topology between interpolators')
        detail = linear + w * (smooth - linear)
        elapsed.append((perf_counter() - start) * 1000.)
        positions.append(detail)
        delta = np.linalg.norm(detail - linear, axis=1) * 10.
        gaps.append(float(delta[boundary].max(initial=0.)))
        change.append(float(delta.max()))
        def area(v):
            a, b, c = v[topology].transpose(1, 0, 2)
            return np.cross(b - a, c - a)
        flipped.append(int((np.sum(area(detail) * area(linear), axis=1) <= 0.).sum()))
    metrics = dict(triangles=len(topology), max_delta_mm=change, flips=flipped,
                   seam_samples=len(boundary), seam_gap_mm=gaps, cpu_subdivide_ms=_stats(elapsed))
    return np.stack(positions), topology, metrics


def surfaces(data):
    report = {}
    if 'mesh' in data:
        _, _, report['follower'] = subdivide(data['mesh'])
    if 'audit' in data:
        doc = data['audit']
        _check(doc['signature']['inputs'] == data['capture_sha256'] and doc['tests'],
               'Different silhouette capture')
        tests = {}
        for frame, values in doc['tests'].items():
            regions = {}
            for region, fields in values.items():
                if not isinstance(fields, dict):
                    continue
                edges = {}
                for name, edge in fields.items():
                    if not isinstance(edge, dict) or 'coverage' not in edge:
                        continue
                    missing = _number(edge['coverage']) < .85 or 'p95' not in edge
                    edges[name] = dict(coverage=edge['coverage'], p95_px=edge.get('p95'),
                                       peak_px=edge.get('maximum'), worst=edge.get('worst'),
                                       hold=missing or _number(edge['p95']) > 1.)
                if edges:
                    regions[region] = edges
            tests[frame] = regions
        report.update(paired_edges=tests, capture_seconds=doc['seconds'])
    _check(report, 'No subdivision evidence')
    report['automatic_lod_verified'] = False
    return report
