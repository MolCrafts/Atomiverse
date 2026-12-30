"""Closed-form checks of eight-node elastic bricks through StaticProblem.run."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_FEM")
fem = atv.finite_element


def _solve(element, material, count, position, held, prescribed, force):
    origins = np.indices(count).reshape(3, -1).T
    corners = origins[:, None, :] + element.nodes().astype(int)
    rows = np.ravel_multi_index(corners.transpose(2, 0, 1), np.array(count) + 1)
    frame = molpy.Frame()
    nodes = molpy.Block()
    for d, axis in enumerate("xyz"):
        nodes[axis] = position[:, d].copy()
        nodes[f"u{axis}"] = np.where(held, prescribed[:, d], 0.0)
        nodes[f"u{axis}_held"] = held.astype(np.int32)
        nodes[f"u{axis}_load"] = force[:, d].copy()
    elements = molpy.Block()
    elements["nodes"] = rows.astype(np.uint64)
    frame["nodes"] = nodes
    frame["elements"] = elements
    problem = fem.StaticProblem()
    problem.set_element(element)
    problem.set_weak_form(material)
    problem.set_linear_solver(fem.BandCholesky())
    residual = problem.run(frame)
    return np.column_stack([frame["nodes"]["u" + axis] for axis in "xyz"]), residual


def test_strain_is_read_only_and_defaults_to_standard():
    element = fem.LinearHexahedron()
    assert element.strain == fem.HexahedronStrain.Standard
    with pytest.raises(AttributeError):
        element.strain = fem.HexahedronStrain.Enhanced
    enhanced = fem.LinearHexahedron(strain=fem.HexahedronStrain.Enhanced)
    assert enhanced.strain == fem.HexahedronStrain.Enhanced
    np.testing.assert_array_equal(enhanced.nodes(), element.nodes())
    assert enhanced.faces() == element.faces()
    assert enhanced.order() == element.order() == 1


def test_run_rotated_patch_with_warped_interior():
    q = np.indices((3, 3, 3)).reshape(3, -1).T / 2
    q[13] = [0.55, 0.45, 0.6]
    rotation = np.array([[1, 2, 2], [2, 1, -2], [-2, 2, -1]]) / 3
    gradient = np.array([[2, 1, 0], [0, 3, 1], [1, 0, 4]]) * 0.001
    exact = q @ gradient.T @ rotation.T
    # Hooke's law with lambda = mu = 4 MPa. Each boundary square gives
    # a quarter of its traction resultant to each corner, including held ones.
    stress = 1000 * np.array([[52, 4, 4], [4, 60, 4], [4, 4, 68]])
    force = np.zeros_like(q)
    for axis in range(3):
        other = np.delete(q, axis, axis=1)
        area = np.prod(np.where(other == 0.5, 0.5, 0.25), axis=1)
        for side in (0, 1):
            face = q[:, axis] == side
            force[face] += (2 * side - 1) * area[face, None] * (rotation @ stress[:, axis])
    element = fem.LinearHexahedron(strain=fem.HexahedronStrain.Enhanced)
    u, residual = _solve(element, fem.Elasticity(1e7, 0.25), (2, 2, 2), q @ rotation.T, q[:, 0] == 0, exact, force)
    assert residual < 1e-10
    scale = np.max(np.abs(exact))
    zero = np.abs(exact) < 1e-14 * scale
    np.testing.assert_allclose(u[~zero], exact[~zero], rtol=1e-8, atol=0)
    np.testing.assert_allclose(u[zero], 0, atol=1e-8 * scale)
    # V sigma : sym(gradient) / 2 = 284 J.
    assert np.vdot(force, u) / 2 == pytest.approx(284, rel=1e-8)


@pytest.mark.parametrize("cells", [1, 10, 20, 40])
def test_run_pure_end_moment(cells):
    # L = 2 m, b = h = 0.1 m, E = 12 GPa, nu = 0. A moment of 100 N m
    # gives curvature M/(EI) = 0.001/m and tip displacement kappa L^2/2.
    x = np.indices((cells + 1, 2, 2)).reshape(3, -1).T * [2 / cells, 0.1, 0.1]
    x[:, 2] -= 0.05
    tip = x[:, 0] == 2
    force = np.zeros_like(x)
    force[tip, 0] = -500 * np.sign(x[tip, 2])  # consistent loads +/- M/(2h)
    data = (fem.Elasticity(12e9, 0), (cells, 1, 1), x, x[:, 0] == 0, np.zeros_like(x), force)
    u, _ = _solve(fem.LinearHexahedron(strain=fem.HexahedronStrain.Enhanced), *data)
    standard, _ = _solve(fem.LinearHexahedron(), *data)
    assert np.mean(standard[tip, 2]) < 0.99 * 0.002  # shear locking
    assert abs(np.mean(u[tip, 2]) / 0.002 - 1) < 0.01
    if cells == 1:
        assert np.vdot(force, u) / 2 == pytest.approx(0.1, rel=1e-8)
        np.testing.assert_allclose(u[tip, 0], -0.002 * x[tip, 2], rtol=1e-8, atol=0)
