"""Causal linear response of measured material points on a passive skin patch.

The inputs are uncorrected carrier positions in cm, local-to-world linear
transforms, and verified local displacement labels in mm. Each material point
has its own acceleration history, including rotational effects. An independent
model can be frozen before capturing a test motion. No skin data is installed.
"""
from time import perf_counter


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _input(world_cm, basis):
    import numpy as np
    points = np.asarray(world_cm, dtype=float)
    linear = np.asarray(basis, dtype=float)
    _check(points.ndim == 3 and points.shape[-1] == 3 and min(points.shape) > 0
           and linear.shape == (len(points), 3, 3)
           and np.isfinite(points).all() and np.isfinite(linear).all()
           and (np.linalg.det(linear) > 0.).all(), 'Invalid point or carrier data')
    return points, linear


def _drivers(world_cm, basis, dt):
    import numpy as np
    x = world_cm * .01
    accel = np.diff(x, n=2, axis=0, prepend=np.repeat(x[:1], 2, axis=0)) / (dt * dt)
    force = (np.array([0., 0., -9.81]) - accel) / 9.81
    return force @ np.linalg.inv(basis).transpose(0, 2, 1)


def fit(clips, *, dt, history, regularization):
    """Fit independent ridge regressions. Reset force history at clip boundaries."""
    import numpy as np
    _check(clips and isinstance(history, int) and history >= 1 and regularization > 0.
           and dt > 0. and np.isfinite([regularization, dt]).all(), 'Invalid response controls')
    x, y = [], []
    for clip in clips:
        p, b = _input(clip['world_cm'], clip['basis'])
        target = np.asarray(clip['local_mm'], dtype=float)
        _check(len(p) >= history and target.shape == p.shape and np.isfinite(target).all()
               and (not y or p.shape[1] == y[0].shape[1]), 'Unpaired response label')
        f = _drivers(p, b, dt)
        padded = np.pad(f, ((history - 1, 0), (0, 0), (0, 0)))
        bank = np.lib.stride_tricks.sliding_window_view(padded, history, axis=0)
        x.append(bank.reshape(len(p), p.shape[1], 3 * history))
        y.append(target)
    inputs = np.concatenate(x).transpose(1, 0, 2)
    labels = np.concatenate(y).transpose(1, 0, 2)
    weights = np.empty((len(inputs), 3 * history, 3))
    penalty = regularization * np.eye(3 * history)
    # Avoid a dense cross-product over all vertices of the body at once.
    for i in range(0, len(inputs), 16):
        a = inputs[i:i + 16]
        t = a.transpose(0, 2, 1)
        weights[i:i + 16] = np.linalg.solve(t @ a + penalty, t @ labels[i:i + 16])
    _check(np.isfinite(weights).all(), 'Non-finite response')
    return dict(weights=weights, history=history, regularization=regularization, dt=dt,
                training_frames=int(inputs.shape[1]))


class Player:
    """Call step once per fixed update and reset after any discontinuity."""

    def __init__(self, model):
        import numpy as np
        self.weights = np.ascontiguousarray(model['weights'], dtype=float)
        self.dt = float(model['dt'])
        self.history = int(model['history'])
        _check(self.history > 0 and self.weights.shape == (len(self.weights), 3 * self.history, 3)
               and len(self.weights) and np.isfinite(self.weights).all() and np.isfinite(self.dt)
               and self.dt > 0., 'Invalid response model')
        self.buffer = np.zeros((len(self.weights), 3, self.history), dtype=float)
        self.last = np.zeros((len(self.weights), 3), dtype=float)
        self.previous = self.last.copy()
        self.reset()

    def reset(self):
        self.buffer.fill(0.)
        self.fresh = True

    def step(self, world_cm, basis):
        """Return local displacement in mm. Only current and earlier inputs are used."""
        import numpy as np
        p, b = _input(np.asarray(world_cm)[None], np.asarray(basis)[None])
        _check(len(p[0]) == len(self.weights), 'Changed material point count')
        p = p[0] * .01
        if self.fresh:
            self.last[:] = self.previous[:] = p
            self.fresh = False
        accel = ((p - self.last) - (self.last - self.previous)) / (self.dt * self.dt)
        self.previous[:] = self.last
        self.last[:] = p
        if self.history > 1:
            self.buffer[:, :, :-1] = self.buffer[:, :, 1:]
        force = (np.array([0., 0., -9.81]) - accel) / 9.81
        self.buffer[:, :, -1] = force @ np.linalg.inv(b[0]).T
        return np.einsum('vi,vij->vj', self.buffer.reshape(len(p), -1), self.weights)


def assess(model, clip, *, regions, motion):
    """Measure a frozen model per frame and region. No fitting happens here."""
    import numpy as np
    p, b = _input(clip['world_cm'], clip['basis'])
    target = np.asarray(clip['local_mm'], dtype=float)
    start, stop = motion
    _check(target.shape == p.shape and np.isfinite(target).all() and 0 <= start < stop <= len(p),
           'Invalid test motion')
    player = Player(model)
    observed, elapsed = [], []
    for position, transform in zip(p, b):
        tick = perf_counter()
        observed.append(player.step(position, transform))
        elapsed.append(1000. * (perf_counter() - tick))
    response = np.asarray(observed)
    _check(np.isfinite(response).all(), 'Non-finite prediction')
    rows = {}
    seen = []
    for name, ids in regions.items():
        ids = np.asarray(ids)
        _check(ids.ndim == 1 and ids.dtype.kind in 'iu' and len(ids) and ids.min() >= 0
               and ids.max() < p.shape[1], 'Invalid region')
        seen.extend(ids.tolist())
        before = np.linalg.norm(target[:, ids], axis=2)
        after = np.linalg.norm(response[:, ids] - target[:, ids], axis=2)
        def summarize(first, last):
            selection = slice(first, last)
            a, z = before[selection].max(1), after[selection].max(1)
            return dict(frames=len(a), before_mm=float(a.max()), peak_mm=float(z.max()),
                        worst_frame=int(z.argmax() + first),
                        worse_frames=(np.flatnonzero(z > a) + first).tolist(),
                        rms_mm=float(np.mean(after[selection]**2)**.5))
        rows[name] = dict(full=summarize(0, len(p)), motion=summarize(start, stop),
                          before_mm=before.max(1).tolist(), peak_mm=after.max(1).tolist())
    _check(sorted(seen) == list(range(p.shape[1])), 'Require one region for each material point')
    return dict(regions=rows, frames=len(p), motion=list(motion),
                history=model['history'], regularization=model['regularization'],
                model_bytes=player.weights.nbytes, training_frames=model['training_frames'],
                state_bytes=player.buffer.nbytes + player.last.nbytes + player.previous.nbytes,
                cpu_p95_ms=float(np.percentile(elapsed, 95)), cpu_peak_ms=float(max(elapsed)))
