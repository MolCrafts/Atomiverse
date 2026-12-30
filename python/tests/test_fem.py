"""Static finite elements from Python (``cpu/finite_element/``).

The C++ unit tests cover the parts; this file covers what only Python
reaches: a mesh whose elements have several nodes crossing as a
``molpy.Frame``, and the answer coming back. The oracle is Hooke's law for a
pulled bar, a field that both elements represent exactly.
"""

from __future__ import annotations

import itertools

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless
from atomiverse._binding import _cpp

skip_module_unless("ATV_BUILD_FEM")

fe = atv.finite_element

_YOUNGS = 70e9  # [Pa]
_POISSON = 0.33
_TRACTION = 70e6  # [Pa]
_ELEMENTS = [fe.LinearTetrahedron, fe.QuadraticTetrahedron]


def test_finite_element_exports_native_bindings() -> None:
    assert {"StaticProblem", "LinearSegment", "AxialBar", "BandCholesky"} <= set(fe.__all__)
    assert fe.__all__ == sorted(set(fe.__all__))
    for name in fe.__all__:
        assert getattr(fe, name) is getattr(_cpp, name)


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


def _pulled_cube(element, traction=_TRACTION) -> molpy.Frame:
    position, rows = _unit_cube(element)
    load = np.zeros(len(position))
    for tetrahedron in rows:
        for face in element.faces():
            nodes = tetrahedron[[node for node, _ in face]]
            if np.all(position[nodes, 0] == 1):
                load[nodes] += traction * 0.5 * np.array([share for _, share in face])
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


def _problem(element, linear_solver=None, *, tol=1e-6) -> fe.StaticProblem:
    problem = fe.StaticProblem(tol=tol)
    problem.set_element(element)
    problem.set_weak_form(fe.Elasticity(youngs_modulus=_YOUNGS, poisson_ratio=_POISSON))
    problem.set_linear_solver(linear_solver or fe.BandCholesky())
    return problem


def _assert_hooke(frame: molpy.Frame) -> None:
    strain = _TRACTION / _YOUNGS
    for axis, slope in zip("xyz", (strain, -_POISSON * strain, -_POISSON * strain), strict=True):
        np.testing.assert_allclose(
            frame["nodes"][f"u{axis}"],
            slope * frame["nodes"][axis],
            atol=1e-9 * strain,
        )


class TestStaticProblem:
    @pytest.mark.parametrize("element", _ELEMENTS)
    @pytest.mark.parametrize("linear_solver", [fe.BandCholesky(), fe.ConjugateGradient(tol=1e-13, max_iter=1000)])
    def test_run_writes_hookes_law_to_the_frame(self, element, linear_solver) -> None:
        frame = _pulled_cube(element())
        assert _problem(element(), linear_solver).run(frame) < 1e-10
        _assert_hooke(frame)

    def test_run_reads_column_major_element_nodes(self) -> None:
        frame = _pulled_cube(fe.QuadraticTetrahedron())
        elements = molpy.Block()
        elements["nodes"] = np.asfortranarray(np.array(frame["elements"]["nodes"]))
        frame["elements"] = elements
        _problem(fe.QuadraticTetrahedron()).run(frame)
        _assert_hooke(frame)

    def test_run_keeps_loads_and_mesh(self) -> None:
        frame = _pulled_cube(fe.LinearTetrahedron())
        before = {key: np.array(frame["nodes"][key]) for key in ("x", "ux_load", "ux_held")}
        _problem(fe.LinearTetrahedron()).run(frame)
        for key, values in before.items():
            np.testing.assert_array_equal(frame["nodes"][key], values)

    def test_run_names_a_missing_column(self) -> None:
        problem = _problem(fe.LinearTetrahedron())
        problem.set_weak_form(fe.Conduction(237))
        with pytest.raises(Exception, match="temperature"):
            problem.run(_pulled_cube(fe.LinearTetrahedron()))

    def test_run_requires_every_part(self) -> None:
        with pytest.raises(RuntimeError, match="set_weak_form"):
            fe.StaticProblem().run(_pulled_cube(fe.LinearTetrahedron()))

    def test_run_rejects_the_mesh_of_another_element(self) -> None:
        with pytest.raises(ValueError, match="4 nodes per element"):
            _problem(fe.QuadraticTetrahedron()).run(_pulled_cube(fe.LinearTetrahedron()))


def test_elasticity_volume_rule() -> None:
    material = fe.Elasticity(2.998, 0.499, volumetric_strain=fe.VolumetricStrain.Nodal)
    assert material.volumetric_strain == fe.VolumetricStrain.Nodal
    assert material.bulk_modulus == pytest.approx(1499 / 3, rel=1e-12, abs=0)
    assert fe.Elasticity(2.998, 0.499).volumetric_strain == fe.VolumetricStrain.Element
    with pytest.raises(AttributeError):
        material.volumetric_strain = fe.VolumetricStrain.Element


def test_nodal_pull_near_incompressibility() -> None:
    # Uniform tensile stress E a, roller supports on the coordinate planes.
    element = fe.LinearTetrahedron()
    frame = _pulled_cube(element, traction=0.002998)
    problem = _problem(element, tol=1e-10)
    problem.set_weak_form(fe.Elasticity(2.998, 0.499, fe.VolumetricStrain.Nodal))
    assert problem.run(frame) < 1e-10
    nodes = frame["nodes"]
    for axis, slope in zip("xyz", (0.001, -0.000499, -0.000499), strict=True):
        np.testing.assert_allclose(nodes[f"u{axis}"], slope * nodes[axis], rtol=1e-8, atol=0)
    # U = E a²/2 for unit volume.
    assert 0.5 * np.dot(nodes["ux_load"], nodes["ux"]) == pytest.approx(1.499e-6, rel=1e-8, abs=0)


def test_nodal_mixed_patch_with_held_boundary() -> None:
    # Translate the six Kuhn tetrahedra to each of eight half-size cubes.
    element = fe.LinearTetrahedron()
    corners, cells = _unit_cube(element)
    grid = np.indices((3, 3, 3)).reshape(3, -1)
    offsets = corners.astype(int) @ [9, 3, 1]
    rows = offsets[:, None] + offsets[None, :]
    frame = molpy.Frame()
    nodes, elements = molpy.Block(), molpy.Block()
    elements["nodes"] = rows[:, cells].reshape(-1, 4).astype(np.uint64)
    # Constant stress has zero divergence. Only the central vertex is free.
    x, y, z = grid / 2
    held = np.any(grid != 1, axis=0)
    for axis, pos, u in zip("xyz", (x, y, z), (x + y, 2 * y, -z), strict=True):
        nodes[axis] = pos.copy()
        nodes[f"u{axis}"] = 0.001 * u * held
        nodes[f"u{axis}_held"] = held.astype(np.int32)
        nodes[f"u{axis}_load"] = np.zeros(len(x))
    frame["nodes"], frame["elements"] = nodes, elements
    problem = _problem(element, tol=1e-10)
    problem.set_weak_form(fe.Elasticity(2.998, 0.499, fe.VolumetricStrain.Nodal))
    assert problem.run(frame) < 1e-10
    for axis, u in zip("xyz", (x + y, 2 * y, -z), strict=True):
        np.testing.assert_allclose(frame["nodes"][f"u{axis}"], 0.001 * u, rtol=1e-8, atol=0)


def test_nodal_two_apex_compliance() -> None:
    # Three shared vertices each have q=(1,-1)/24 and W=1/8. Inverting
    # K = [[6028,-2998],[-2998,4513]]/144 for a load (0.001,0)
    # gives both displacements below. Full integration leaves M at rest.
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -2]], dtype=float)
    frame = molpy.Frame()
    nodes, elements = molpy.Block(), molpy.Block()
    for axis, pos in zip("xyz", points.T, strict=True):
        nodes[axis] = pos.copy()
        nodes[f"u{axis}"] = np.zeros(5)
        nodes[f"u{axis}_held"] = np.ones(5, dtype=np.int32)
        nodes[f"u{axis}_load"] = np.zeros(5)
    nodes["uz_held"] = np.array([1, 1, 1, 0, 0], dtype=np.int32)
    nodes["uz_load"] = np.array([0, 0, 0, 0.001, 0])
    elements["nodes"] = np.array([[0, 1, 2, 3], [0, 2, 1, 4]], dtype=np.uint64)
    frame["nodes"], frame["elements"] = nodes, elements
    problem = _problem(fe.LinearTetrahedron(), tol=1e-10)
    problem.set_weak_form(fe.Elasticity(2.998, 0.499))
    assert problem.run(frame) < 1e-10
    assert frame["nodes"]["uz"][4] == 0
    problem.set_weak_form(fe.Elasticity(2.998, 0.499, fe.VolumetricStrain.Nodal))
    assert problem.run(frame) < 1e-10
    np.testing.assert_allclose(frame["nodes"]["uz"][3:], [4513 / 126502500, 1499 / 63251250], rtol=1e-8, atol=0)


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
    problem = fe.StaticProblem()
    problem.set_element(fe.LinearSegment())
    problem.set_weak_form(fe.AxialBar(axial_stiffness=100.0))
    problem.set_linear_solver(fe.BandCholesky())
    problem.run(frame)
    np.testing.assert_allclose(frame["nodes"]["ux"], [0.0, 0.05, 0.15], atol=1e-14)


def test_hexahedron_stretches_and_narrows() -> None:
    """One unit cell pulled along x: strain F / E, and -nu F / E across."""
    element, force, youngs, poisson = fe.LinearHexahedron(), 2.0, 100.0, 0.3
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
    problem = fe.StaticProblem()
    problem.set_element(element)
    problem.set_weak_form(fe.Elasticity(youngs_modulus=youngs, poisson_ratio=poisson))
    problem.set_linear_solver(fe.BandCholesky())
    problem.run(frame)
    strain = force / youngs
    for d, (axis, exact) in enumerate(zip("xyz", (strain, -poisson * strain, -poisson * strain), strict=True)):
        np.testing.assert_allclose(frame["nodes"][f"u{axis}"], exact * position[:, d], atol=1e-14)
