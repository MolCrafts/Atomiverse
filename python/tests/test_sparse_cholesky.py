"""Exact fields on renumbered meshes through the public sparse direct solver."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_FEM")
fem = atv.finite_element


def _mesh(position, connectivity, name, values, held, loads):
    frame = molpy.Frame()
    nodes, elements = molpy.Block(), molpy.Block()
    for d, axis in enumerate("xyz"):
        nodes[axis] = position[:, d].astype(float)
    nodes[name] = values
    nodes[name + "_held"] = held.astype(np.int32)
    nodes[name + "_load"] = loads
    elements["nodes"] = connectivity.astype(np.uint64)
    frame["nodes"], frame["elements"] = nodes, elements
    return frame


def _run(frame, element, form):
    problem = fem.StaticProblem(tol=1e-10)
    problem.set_element(element)
    problem.set_weak_form(form)
    problem.set_linear_solver(fem.SparseCholesky())
    return problem.run(frame)


def test_bar_point_load():
    # EA = h = 1. Superpose the linear end data and the discrete Dirichlet
    # Green column at j (continuous, with slope drop one) times the load.
    n = 32768
    j = n // 4
    i = np.arange(n + 1)
    row = (16384 * i + 37) % (n + 1)
    position = np.zeros((n + 1, 3))
    position[row, 0] = i
    held = (i == 0) | (i == n)
    exact = 2 + i / n + np.minimum(i, j) * (n - np.maximum(i, j)) / n**2
    values = np.zeros(n + 1)
    values[row[held]] = exact[held]
    loads = np.zeros(n + 1)
    loads[row[j]] = 1 / n
    edges = np.column_stack((row[:-1], row[1:]))
    frame = _mesh(position, edges, "ux", values, position[:, 0] % n == 0, loads)
    assert _run(frame, fem.LinearSegment(), fem.AxialBar(1)) < 1e-10
    actual = frame["nodes"]["ux"][row]
    np.testing.assert_array_equal(actual[held], exact[held])
    np.testing.assert_allclose(actual, exact, rtol=1e-8, atol=0)


def test_insulated_slab():
    # Fourier's law gives constant flux. The trilinear basis reproduces
    # T = 300 + 2 x exactly between the isothermal end faces.
    cells = np.array([32, 24, 8])
    element = fem.LinearHexahedron()
    grid = np.indices(cells + 1).reshape(3, -1).T
    origins = np.indices(cells).reshape(3, -1).T
    corners = origins[:, None, :] + element.nodes().astype(int)
    indices = np.ravel_multi_index(corners.transpose(2, 0, 1), cells + 1)
    row = (3712 * np.arange(len(grid)) + 37) % len(grid)
    position = np.empty_like(grid)
    position[row] = grid
    x = position[:, 0]
    held = (x == 0) | (x == cells[0])
    exact = 300.0 + 2 * x
    frame = _mesh(position, row[indices], "temperature", np.where(held, exact, 0.0), held, np.zeros(len(x)))
    assert _run(frame, element, fem.Conduction(237)) < 1e-10
    actual = frame["nodes"]["temperature"]
    np.testing.assert_array_equal(actual[held], exact[held])
    np.testing.assert_allclose(actual, exact, rtol=1e-8, atol=0)


@pytest.mark.parametrize(
    "x, edges",
    [([0, 1, 2, 3], [[0, 1], [2, 3]]), ([0, 1, 2, 3, 303], [[0, 1], [2, 3], [3, 4]])],
)
def test_disconnected_bar_preserves_frame_on_failure(x, edges):
    # Translating all nodes from 2 onward leaves every segment strain zero,
    # even when the last segment is 300 times longer than its neighbor.
    n = len(x)
    position = np.zeros((n, 3))
    position[:, 0] = x
    frame = _mesh(position, np.array(edges), "ux", np.arange(n, dtype=float), np.arange(n) == 0, np.zeros(n))
    with pytest.raises(RuntimeError, match="SparseCholesky"):
        _run(frame, fem.LinearSegment(), fem.AxialBar(1))
    np.testing.assert_array_equal(frame["nodes"]["ux"], np.arange(n, dtype=float))
