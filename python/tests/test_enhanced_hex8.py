"""Strain option of eight-node elastic bricks, read back and through StaticProblem.run."""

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


def test_run_pure_end_moment():
    # L = 2 m, b = h = 0.1 m, E = 12 GPa, nu = 0. A moment of 100 N m
    # gives curvature M/(EI) = 0.001/m and tip displacement kappa L^2/2.
    x = np.indices((2, 2, 2)).reshape(3, -1).T * [2, 0.1, 0.1]
    x[:, 2] -= 0.05
    tip = x[:, 0] == 2
    force = np.zeros_like(x)
    force[tip, 0] = -500 * np.sign(x[tip, 2])  # consistent loads +/- M/(2h)
    data = (fem.Elasticity(12e9, 0), (1, 1, 1), x, x[:, 0] == 0, np.zeros_like(x), force)
    u, _ = _solve(fem.LinearHexahedron(strain=fem.HexahedronStrain.Enhanced), *data)
    standard, _ = _solve(fem.LinearHexahedron(), *data)
    assert np.mean(standard[tip, 2]) < 0.99 * 0.002  # shear locking
    assert abs(np.mean(u[tip, 2]) / 0.002 - 1) < 0.01
    assert np.vdot(force, u) / 2 == pytest.approx(0.1, rel=1e-8)
