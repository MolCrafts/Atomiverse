"""Static finite elements from Python (``cpu/finite_element/``).

The C++ unit tests cover the parts; this file covers what only Python
reaches: a mesh whose elements have several nodes crossing as a
``molpy.Frame``, and the answer coming back. The oracle is Hooke's law for a
pulled bar, a field that both elements represent exactly.
"""

from __future__ import annotations

import itertools

import molpy
import numpy as np
import pytest

from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_FEM")

from atomiverse.finite_element import (
    AxialBar,
    BandCholesky,
    Conduction,
    ConjugateGradient,
    Elasticity,
    LinearHexahedron,
    LinearSegment,
    LinearTetrahedron,
    QuadraticTetrahedron,
    StaticProblem,
)

_YOUNGS = 70e9  # [Pa]
_POISSON = 0.33
_TRACTION = 70e6  # [Pa]
_ELEMENTS = [LinearTetrahedron, QuadraticTetrahedron]


def _unit_cube(element) -> tuple[np.ndarray, np.ndarray]:
    """Node positions and element nodes of a cube cut into six tetrahedra."""
    at = element.nodes()
    points = []
    for axes in itertools.permutations(range(3)):
        steps = np.eye(3)[list(axes)]
        corner = np.vstack([np.zeros(3), np.cumsum(steps, axis=0)])
        edge = corner[1:] - corner[0]
        if np.linalg.det(edge) < 0:
            edge = edge[[0, 2, 1]]
        points.append(at @ edge)
    position, rows = np.unique(np.concatenate(points), axis=0, return_inverse=True)
    return position, rows.reshape(6, len(at)).astype(np.uint64)


def _pulled_cube(element) -> molpy.Frame:
    position, rows = _unit_cube(element)
    load = np.zeros(len(position))
    for tetrahedron in rows:
        for face in element.faces():
            nodes = tetrahedron[[node for node, _ in face]]
            if np.all(position[nodes, 0] == 1):
                load[nodes] += _TRACTION * 0.5 * np.array([share for _, share in face])
    frame = molpy.Frame()
    nodes = molpy.Block()
    for d, axis in enumerate("xyz"):
        nodes[axis] = position[:, d].copy()
        nodes[f"u{axis}"] = np.zeros(len(position))
        nodes[f"u{axis}_load"] = load if axis == "x" else np.zeros(len(position))
        nodes[f"u{axis}_held"] = (position[:, d] == 0).astype(np.int32)
    elements = molpy.Block()
    elements["nodes"] = rows
    frame["nodes"] = nodes
    frame["elements"] = elements
    return frame


def _problem(element, linear_solver=None) -> StaticProblem:
    problem = StaticProblem()
    problem.set_element(element)
    problem.set_weak_form(Elasticity(youngs_modulus=_YOUNGS, poisson_ratio=_POISSON))
    problem.set_linear_solver(linear_solver or BandCholesky())
    return problem


def _assert_hooke(frame: molpy.Frame) -> None:
    strain = _TRACTION / _YOUNGS
    for axis, slope in zip("xyz", (strain, -_POISSON * strain, -_POISSON * strain)):
        np.testing.assert_allclose(
            frame["nodes"][f"u{axis}"],
            slope * frame["nodes"][axis],
            atol=1e-9 * strain,
        )


class TestStaticProblem:
    @pytest.mark.parametrize("element", _ELEMENTS)
    @pytest.mark.parametrize(
        "linear_solver", [BandCholesky(), ConjugateGradient(tol=1e-13, max_iter=1000)]
    )
    def test_run_writes_hookes_law_to_the_frame(self, element, linear_solver) -> None:
        frame = _pulled_cube(element())
        assert _problem(element(), linear_solver).run(frame) < 1e-10
        _assert_hooke(frame)

    def test_run_reads_column_major_element_nodes(self) -> None:
        frame = _pulled_cube(QuadraticTetrahedron())
        elements = molpy.Block()
        elements["nodes"] = np.asfortranarray(np.array(frame["elements"]["nodes"]))
        frame["elements"] = elements
        _problem(QuadraticTetrahedron()).run(frame)
        _assert_hooke(frame)

    def test_run_keeps_loads_and_mesh(self) -> None:
        frame = _pulled_cube(LinearTetrahedron())
        before = {
            key: np.array(frame["nodes"][key]) for key in ("x", "ux_load", "ux_held")
        }
        _problem(LinearTetrahedron()).run(frame)
        for key, values in before.items():
            np.testing.assert_array_equal(frame["nodes"][key], values)

    def test_run_names_a_missing_column(self) -> None:
        problem = _problem(LinearTetrahedron())
        problem.set_weak_form(Conduction(237))
        with pytest.raises(Exception, match="temperature"):
            problem.run(_pulled_cube(LinearTetrahedron()))

    def test_run_requires_every_part(self) -> None:
        with pytest.raises(RuntimeError, match="set_weak_form"):
            StaticProblem().run(_pulled_cube(LinearTetrahedron()))

    def test_run_rejects_the_mesh_of_another_element(self) -> None:
        with pytest.raises(ValueError, match="4 nodes per element"):
            _problem(QuadraticTetrahedron()).run(_pulled_cube(LinearTetrahedron()))


def test_bar_follows_hooke() -> None:
    """A bar of two segments, held at x = 0 and pulled at x = 3: u = F x / EA."""
    frame = molpy.Frame()
    nodes = molpy.Block()
    nodes["x"] = np.array([0.0, 1.0, 3.0])
    nodes["y"] = np.zeros(3)
    nodes["z"] = np.zeros(3)
    nodes["ux"] = np.zeros(3)
    nodes["ux_load"] = np.array([0.0, 0.0, 5.0])
    nodes["ux_held"] = np.array([1, 0, 0], dtype=np.int32)
    elements = molpy.Block()
    elements["nodes"] = np.array([[0, 1], [1, 2]], dtype=np.uint64)
    frame["nodes"] = nodes
    frame["elements"] = elements
    problem = StaticProblem()
    problem.set_element(LinearSegment())
    problem.set_weak_form(AxialBar(axial_stiffness=100.0))
    problem.set_linear_solver(BandCholesky())
    problem.run(frame)
    np.testing.assert_allclose(frame["nodes"]["ux"], [0.0, 0.05, 0.15], atol=1e-14)


def test_hexahedron_stretches_and_narrows() -> None:
    """One unit cell pulled along x: strain F / E, and -nu F / E across."""
    element, force, youngs, poisson = LinearHexahedron(), 2.0, 100.0, 0.3
    position = element.nodes()
    frame = molpy.Frame()
    nodes = molpy.Block()
    for d, axis in enumerate("xyz"):
        nodes[axis] = position[:, d].copy()
        nodes[f"u{axis}"] = np.zeros(8)
        nodes[f"u{axis}_load"] = np.zeros(8)
        nodes[f"u{axis}_held"] = (position[:, d] == 0).astype(np.int32)
    load = np.zeros(8)
    for face in element.faces():
        if all(position[node, 0] == 1 for node, _ in face):
            for node, share in face:
                load[node] += force * share
    nodes["ux_load"] = load
    elements = molpy.Block()
    elements["nodes"] = np.arange(8, dtype=np.uint64).reshape(1, 8)
    frame["nodes"] = nodes
    frame["elements"] = elements
    problem = StaticProblem()
    problem.set_element(element)
    problem.set_weak_form(Elasticity(youngs_modulus=youngs, poisson_ratio=poisson))
    problem.set_linear_solver(BandCholesky())
    problem.run(frame)
    strain = force / youngs
    for d, (axis, exact) in enumerate(
        zip("xyz", (strain, -poisson * strain, -poisson * strain), strict=True)
    ):
        np.testing.assert_allclose(
            frame["nodes"][f"u{axis}"], exact * position[:, d], atol=1e-14
        )
