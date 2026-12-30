"""Exact field on a renumbered bar through the public sparse direct solver."""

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
    n = 8
    j = n // 4
    i = np.arange(n + 1)
    row = (4 * i + 2) % (n + 1)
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


def test_disconnected_bar_preserves_frame_on_failure():
    # Translating nodes 2 and 3 leaves every segment strain zero.
    x, edges = [0, 1, 2, 3], [[0, 1], [2, 3]]
    n = len(x)
    position = np.zeros((n, 3))
    position[:, 0] = x
    frame = _mesh(position, np.array(edges), "ux", np.arange(n, dtype=float), np.arange(n) == 0, np.zeros(n))
    with pytest.raises(RuntimeError, match="SparseCholesky"):
        _run(frame, fem.LinearSegment(), fem.AxialBar(1))
    np.testing.assert_array_equal(frame["nodes"]["ux"], np.arange(n, dtype=float))
