"""Replay an open arc and an analytic normal perturbation via public MD."""

import json

import numpy as np
from replay import read, trajectory

i = np.arange(601)
a = 2 * np.pi * i / 607
radius = 0.4 / np.sin(np.pi / 607)
positions = np.column_stack(
    (90 + radius * np.cos(a), 90 + radius * np.sin(a), 90 + 0.6 * (i % 2))
)
edges = np.column_stack((i[:-1], i[1:]))
for manufactured in (False, True):
    x = positions.copy()
    if manufactured:
        # A translation is tangent. Add J^T lambda at the satisfied geometry.
        tangent = np.array([0.02, -0.01, 0.03])
        v = np.tile(tangent, (len(i), 1))
        impulse = np.diff(x, axis=0) * (0.01 * np.cos(a[:-1, None]))
        v[1:] += impulse
        v[:-1] -= impulse
    else:
        x[0, 0] += 0.005
        v = np.column_stack((0.02 * np.cos(a), 0.01 * np.sin(a), 0.03 * (i % 2)))
    data = np.column_stack((np.full(len(i), 2), x, v))
    md, frame = trajectory(data, 180, edges, 1.0)
    for steps in [0] if manufactured else [0, 4]:
        md.run(frame, steps)
        ids, current, velocity = read(frame)
        np.testing.assert_array_equal(ids, i + 1)
        assert np.isfinite(current).all() and np.isfinite(velocity).all()
        bonds = np.diff(current, axis=0)
        residual = abs((bonds * np.diff(velocity, axis=0)).sum(axis=1))
        errors = dict(
            distance=abs(np.linalg.norm(bonds, axis=1) - 1).max(),
            tangent=residual.max(),
            momentum=abs(velocity.sum(axis=0) - v.sum(axis=0)).max(),
        )
        if manufactured:
            errors["projection"] = abs(velocity - tangent).max()
        print(
            json.dumps(
                dict(
                    manufactured=manufactured,
                    steps=steps,
                    edge=int(residual.argmax()),
                    **errors,
                )
            )
        )
        assert all(value <= 1e-12 for value in errors.values()), errors
