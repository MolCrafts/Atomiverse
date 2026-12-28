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


def translated(start, rotation, frozen=False, reverse=False, reject=False):
    f = molpy.Frame()
    f.meta["units_style"] = "metal"
    f.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    atoms.insert("tag", np.array([7], dtype=np.int32))
    for k, v in zip("xyz", rotation @ start, strict=True):
        atoms.insert(k, np.array([v]))
    f["atoms"] = atoms
    if frozen:
        block = molpy.Block()
        for key, value in dict(tag=7, fixed_x=0, fixed_y=1, fixed_z=0).items():
            block.insert(key, np.array([value], dtype=np.int32))
        f["fixed_axes"] = block

    def evaluate(sign):
        def callback(frame):
            x, y, z = rotation.T @ coordinates(frame)
            frame.meta["energy"] = float(
                ((x + sign) ** 2 + 4 * (y - 2) ** 2 + z * z) / 2 + (sign < 0)
            )
            force = rotation @ [-x - sign, 4 * (2 - y), -z]
            for key, v in zip("xyz", force, strict=True):
                frame["atoms"]["f" + key] = np.array([v])
            return force

        return callback

    method = MECP(1e-10, 1e-10, max_step=5, max_backtracks=0 if reject else 31)
    method.set_surface_a(evaluate(-1 if reverse else 1))
    method.set_surface_b(evaluate(1 if reverse else -1))

    def state():
        return [
            *coordinates(f),
            f.meta["energy"],
            *(f["atoms"]["f" + k][0] for k in "xyz"),
            method.energy_a,
            method.energy_b,
            method.gap,
            method.projected_force_norm,
        ]

    if reject:
        method.run(f, 0)
        initial = state()
        assert method.run(f, 1) == 0 and method.stop_reason == "line_search_failed"
        assert state() == initial and method.rejected_trials == 1
    else:
        method.run(f, 100)
        assert method.converged
    q = coordinates(f)
    x, y, z = rotation.T @ q
    fixed = frozen or reject
    if fixed:
        assert y == 1
    target = rotation @ [0.5, 1 if fixed else 2, 0]
    energy = 25 / 8 if fixed else 9 / 8
    np.testing.assert_allclose(q, target, rtol=0, atol=1e-8)
    assert abs(2 * x - 1) <= 1e-10 and abs(method.gap) <= 1e-10
    assert (
        abs(method.projected_force_norm - np.hypot(0 if frozen else 4 * (2 - y), z))
        <= 1e-10
    )
    assert (
        max(
            abs(e - energy)
            for e in (method.energy_a, method.energy_b, f.meta["energy"])
        )
        <= 1e-9
    )
    for sign in (1, -1):
        np.testing.assert_allclose(
            evaluate(sign)(f.copy()),
            rotation @ [-0.5 - sign, 4 if fixed else 0, 0],
            atol=1e-8,
            rtol=0,
        )
    np.testing.assert_allclose(
        state()[4:7], rotation @ [-0.5, 4 if fixed else 0, 0], atol=1e-8, rtol=0
    )
    assert f["atoms"]["tag"][0] == 7
    print(
        json.dumps(
            dict(
                start=start,
                rotation=rotation.tolist(),
                frozen=frozen,
                reverse=reverse,
                reject=reject,
                state=state(),
                reason=method.stop_reason,
            )
        )
    )


if __name__ == "__main__":
    main()
    for reverse in (False, True):
        translated([0, 1, 1], np.eye(3), reverse=reverse)
        translated([0.5, 1, 0], np.eye(3), reverse=reverse)
        translated([0, 1, 1], np.eye(3), frozen=True, reverse=reverse)
        translated(
            [0, 1, 1], np.array([[3, -4, 0], [4, 3, 0], [0, 0, 5]]) / 5, reverse=reverse
        )
    translated([0.5, 1, 0], np.eye(3), reject=True)
