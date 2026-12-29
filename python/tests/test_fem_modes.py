"""Closed-form spectra of a discrete bar and an affine tetrahedron."""

import math

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_FEM")


def _mesh(xyz, connectivity, axes):
    frame = molpy.Frame()
    nodes = molpy.Block()
    for axis, coordinate in zip("xyz", xyz.T, strict=True):
        nodes[axis] = coordinate.copy()
    for axis in axes:
        # Nonzero values and loads must have no effect on homogeneous increments.
        nodes[f"u{axis}"] = np.linspace(1.0, 2.0, len(xyz))
        nodes[f"u{axis}_load"] = np.linspace(3.0, 4.0, len(xyz))
        nodes[f"u{axis}_held"] = np.zeros(len(xyz), dtype=np.int32)
    elements = molpy.Block()
    elements["nodes"] = np.asarray(connectivity, dtype=np.uint64)
    frame["nodes"] = nodes
    frame["elements"] = elements
    return frame


def _check_spectrum(omega, exact_squared):
    assert omega.shape == exact_squared.shape
    np.testing.assert_allclose(omega, np.sqrt(exact_squared), rtol=1e-8, atol=0)
    np.testing.assert_allclose(omega**2, exact_squared, rtol=1e-8, atol=0)


def _check_modes(omega, modes, mass, stiffness_action, free):
    assert modes.shape == (len(omega), len(mass))
    assert np.all(modes[:, ~free] == 0)
    assert np.max(abs((modes * mass) @ modes.T - np.eye(len(omega)))) < 1e-10
    # Scale by the spectral radius so the same test also covers rigid motions.
    residual = stiffness_action - omega[:, None] ** 2 * modes * mass
    scale = omega[-1] ** 2 * np.linalg.norm(modes * mass, axis=1)
    assert np.max(np.linalg.norm(residual[:, free], axis=1) / scale) < 1e-10


@pytest.mark.parametrize("order", [list(range(9)), [0, 1, 2, 3, 4, 6, 5, 7, 8]])
def test_fixed_free_bar(order):
    # Each segment has stiffness k and mass m, with m/2 at the free tip.
    # The spring recurrence on sin(j θ) gives ω² = 4k/m sin²(θ/2).
    # The half-mass tip requires cos(N θ) = 0 and the modal mass is Nm/2.
    n, h, ea, density = 8, 0.5, 18.0, 4.0
    k, m = ea / h, density * h
    xyz = np.zeros((n + 1, 3))
    # Renumbering two interior nodes leaves a tridiagonal prefix coupled
    # to a block that requires both reduction and back-transformation.
    xyz[order, 0] = h * np.arange(n + 1)
    frame = _mesh(xyz, np.column_stack((order[:-1], order[1:])), "x")
    nodes = frame["nodes"]
    nodes["ux_held"] = (xyz[:, 0] == 0).astype(np.int32)
    frame["nodes"] = nodes
    keys = ("x", "y", "z", "ux", "ux_load", "ux_held")
    before = {key: np.array(frame["nodes"][key]) for key in keys}
    connectivity = np.array(frame["elements"]["nodes"])

    fem = atv.finite_element
    problem = fem.ElasticModes(density=density)
    problem.set_element(fem.LinearSegment())
    problem.set_weak_form(fem.AxialBar(ea))
    omega, modes = problem.run(frame)
    modes = modes[:, order]
    theta = [(2 * r - 1) * math.pi / (2 * n) for r in range(1, n + 1)]
    _check_spectrum(omega, np.array([4 * k / m * math.sin(t / 2) ** 2 for t in theta]))
    exact = math.sqrt(2 / (n * m)) * np.sin(np.outer(theta, np.arange(n + 1)))
    np.testing.assert_allclose(modes * np.sign(modes[:, 1:2]), exact, rtol=1e-8, atol=0)
    mass = np.full(n + 1, m)
    mass[[0, -1]] *= 0.5
    tension = k * np.diff(modes, axis=1)
    action = -np.diff(tension, axis=1, prepend=0, append=0)
    _check_modes(omega, modes, mass, action, xyz[order, 0] != 0)
    for key, values in before.items():
        np.testing.assert_array_equal(frame["nodes"][key], values)
    np.testing.assert_array_equal(frame["elements"]["nodes"], connectivity)


def test_free_tetrahedron_and_component_hold():
    # V = 1/3, λ = μ = 4 and nodal mass = 2. Centered X has XᵀX = I.
    # For an affine displacement with gradient H, the stiffness form is
    # V(λ tr(H)² + 2μ ||sym H||²) and the centered mass form is 2||H||².
    # Thus the five traceless strains give 4/3 and dilation gives 10/3.
    xyz = np.array([[0, 0, 0], [1, 0, 1], [1, 1, 0], [0, 1, 1]], dtype=float)
    x = xyz - xyz.mean(axis=0)
    frame = _mesh(xyz, [[0, 1, 2, 3]], "xyz")
    fem = atv.finite_element
    problem = fem.ElasticModes(24)
    problem.set_element(fem.LinearTetrahedron())
    problem.set_weak_form(fem.Elasticity(10, 0.25))
    omega, modes = problem.run(frame)
    _check_spectrum(omega, np.array([0.0] * 6 + [4 / 3] * 5 + [10 / 3]))
    rigid = modes[omega == 0]
    assert len(rigid) == 6
    for axis in np.eye(3):
        for motion in (np.tile(axis, (4, 1)), np.cross(axis, x)):
            unit = motion.ravel() / math.sqrt(2 * np.sum(motion**2))
            assert np.linalg.norm(unit - 2 * rigid.T @ (rigid @ unit)) < 1e-10

    def check_strain(w, phi, free):
        action = []
        for u in phi.reshape(-1, 4, 3):
            gradient = u.T @ x
            stress = 4 * (np.trace(gradient) * np.eye(3) + gradient + gradient.T)
            action.append((x @ stress / 3).ravel())
        _check_modes(w, phi, np.full(12, 2.0), np.array(action), free)

    free = np.ones(12, dtype=bool)
    check_strain(omega, modes, free)
    # A single y hold on the second node removes one rigid direction.
    nodes = frame["nodes"]
    nodes["uy_held"] = np.array([0, 1, 0, 0], dtype=np.int32)
    frame["nodes"] = nodes
    free[4] = False
    held_omega, held_modes = problem.run(frame)
    assert held_omega.shape == (11,)
    assert np.count_nonzero(held_omega == 0) == 5
    assert np.all(np.diff(held_omega) >= 0)
    check_strain(held_omega, held_modes, free)
    # The first result still owns its data after a second run.
    check_strain(omega, modes, np.ones(12, dtype=bool))


def test_bar_rejects_transverse_segment():
    frame = _mesh(np.array([[0.0, 0, 0], [1.0, 1, 0]]), [[0, 1]], "x")
    fem = atv.finite_element
    problem = fem.ElasticModes(1)
    problem.set_element(fem.LinearSegment())
    problem.set_weak_form(fem.AxialBar(1))
    with pytest.raises(ValueError, match="x axis"):
        problem.run(frame)


def test_free_disconnected_bars_keep_both_translations():
    # Two independent springs of unit length, each with two unit endpoint masses.
    # Scaling EA down rules out a fixed absolute cutoff on squared frequency.
    xyz = np.array([[0.0, 0, 0], [1.0, 0, 0], [2.0, 1, 0], [3.0, 1, 0]])
    frame = _mesh(xyz, [[0, 1], [2, 3]], "x")
    fem = atv.finite_element
    problem = fem.ElasticModes(2)
    problem.set_element(fem.LinearSegment())
    problem.set_weak_form(fem.AxialBar(1e-18))
    omega, modes = problem.run(frame)
    _check_spectrum(omega, np.array([0.0, 0.0, 2e-18, 2e-18]))
    shifts = np.repeat(np.eye(2), 2, axis=1) / math.sqrt(2)
    np.testing.assert_allclose(shifts @ modes[:2].T @ modes[:2], shifts, atol=1e-10, rtol=0)
