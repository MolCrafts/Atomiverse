"""Public crossing replay in metal units. See REFERENCE.md for exact pins."""

import json

import molpy
import numpy as np

from atomiverse.path import MECP


def coordinates(frame):
    return np.column_stack([frame["atoms"][k] for k in "xyz"]).ravel()


def model(q):
    gradient = np.resize([2, 4, 6], len(q)) * q
    if len(q) == 3:
        gap = q[0] - 1 - q[1] ** 2
        normal = np.array([1, -2 * q[1], 0])
    else:
        normal = np.array([1, 2, 0, 1, 0, 0])
        gap = normal @ q - 3
    return gradient @ q / 2, gradient, gap, normal


def surface(sign, offset=0, reject=False):
    def evaluate(frame):
        q = coordinates(frame)
        mean, g, c, n = model(q)
        frame.meta["energy"] = float(
            mean + sign * c / 2 + offset + (100 if reject and q.any() else 0)
        )
        for k, axis in enumerate("xyz"):
            frame["atoms"]["f" + axis] = (-g - sign * n / 2)[k::3].copy()

    return evaluate


def run(start, budget=100, reverse=False, fixed=False, special=None):
    f = molpy.Frame()
    f.meta["units_style"] = "metal"
    f.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    for k, axis in enumerate("xyz"):
        atoms.insert(axis, np.array(start[k::3], dtype=float))
    tags = np.array([41, 7][: len(start) // 3], dtype=np.int32)
    atoms.insert("tag", tags)
    if fixed:
        atoms.insert("fixed", np.array([0, 1], dtype=np.int32))
    f["atoms"] = atoms
    search = MECP(gap_tol=1e-10, force_tol=1e-10)
    sign = -1 if reverse else 1
    a, b = special or (surface(sign), surface(-sign))
    search.set_surface_a(a)
    search.set_surface_b(b)
    updates = search.run(f, budget)
    q = coordinates(f)
    forces = np.column_stack([f["atoms"]["f" + k] for k in "xyz"]).ravel()
    print(
        json.dumps(
            dict(
                start=start,
                reverse=reverse,
                fixed=fixed,
                updates=updates,
                reason=search.stop_reason,
                q=q.tolist(),
                energy_a=search.energy_a,
                energy_b=search.energy_b,
                gap=search.gap,
                norm=search.projected_force_norm
                if search.stop_reason != "singular"
                else None,
                forces=forces.tolist(),
            )
        ),
        flush=True,
    )
    np.testing.assert_array_equal(f["atoms"]["tag"], tags)
    if fixed:
        np.testing.assert_array_equal(q[3:], start[3:])
    if special is None:
        mean, g, c, n = model(q)
        assert abs(f.meta["energy"] - mean) <= 1e-8
        assert abs(search.energy_a - (mean + sign * c / 2)) <= 1e-8
        assert abs(search.energy_b - (mean - sign * c / 2)) <= 1e-8
        np.testing.assert_allclose(forces, -g, rtol=0, atol=1e-8)
        if budget == 100:
            assert abs(search.gap) <= 1e-10 and abs(c) <= 1e-10, "off-seam gap"
            if fixed:
                g, n = g[:3], n[:3]
            assert np.linalg.norm(g - n * (g @ n) / (n @ n)) <= 1e-10
            assert search.projected_force_norm <= 1e-10 and search.converged
    return search, q, updates


def main():
    for start, fixed, target, energy in [
        ([0] * 6, False, [0.75, 0.75, 0, 0.75, 0, 0], 9 / 4),
        ([2, -1, 1, 0, 1, -1], False, [0.75, 0.75, 0, 0.75, 0, 0], 9 / 4),
        ([3, 0, 0, 0, 0, 0], False, [0.75, 0.75, 0, 0.75, 0, 0], 9 / 4),
        ([0, -1, 2, 1, 0, 0], True, [2 / 3, 2 / 3, 0, 1, 0, 0], 7 / 3),
        ([-0.2, 0.6, 1], False, [1, 0, 0], 1),
        ([2, -1, 0], False, [1, 0, 0], 1),
    ]:
        for reverse in (False, True):
            search, q, _ = run(start, reverse=reverse, fixed=fixed)
            np.testing.assert_allclose(q, target, rtol=0, atol=1e-8)
            assert (
                max(abs(e - energy) for e in (search.energy_a, search.energy_b)) <= 1e-8
            )
    for offset in (0, 1):
        search, _, updates = run([0] * 3, special=(surface(0, offset), surface(0)))
        assert (
            search.stop_reason == "singular" and updates == 0 and not search.converged
        )
    for budget in (0, 1):
        search, q, updates = run([0] * 3, budget)
        assert search.stop_reason == "max_iter" and updates == budget
        np.testing.assert_allclose(q, [0.2 * budget, 0, 0], atol=1e-14)
    search, _, updates = run([1, 0, 0], 0)
    assert search.converged and updates == 0
    search, q, updates = run(
        [0] * 3, special=(surface(1, reject=True), surface(-1, reject=True))
    )
    assert search.stop_reason == "line_search_failed" and updates == 0
    np.testing.assert_array_equal(q, [0] * 3)


if __name__ == "__main__":
    main()
