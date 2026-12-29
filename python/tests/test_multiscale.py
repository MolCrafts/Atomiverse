"""Atoms tied to a finite-element solid from Python (``cpu/multiscale/``).

The C++ unit tests cover the components; this file covers what only Python
reaches: the solid and its ties crossing in the ``molpy.Frame`` of an ``MD``
run, and going on in the next call. The oracle is the same motion integrated
in numpy: one atom, a spring, and a bar with one free node.
"""

from __future__ import annotations

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_FEM", "ATV_BUILD_MD", "ATV_BUILD_POTENTIALS")

from atomiverse.finite_element import (
    AxialBar,
    LinearSegment,
    QuadraticHexahedron,
)
from atomiverse.multiscale import ContinuumTie, ElasticSolid, add_ties

_DT = 0.01
_SPRING = 5.0
_STIFFNESS, _LENGTH, _DENSITY = 8.0, 2.0, 1.5
_MASSES = np.array([1.0, _DENSITY * _LENGTH / 2])  # the atom and the free node


def _bar_frame() -> molpy.Frame:
    """A bar from x = 5 to its held end x = 7, and an atom tied to its free end."""
    frame = molpy.Frame()
    atoms = molpy.Block()
    for axis, at in zip("xyz", (5.0, 5.0, 5.0), strict=True):
        atoms[axis] = np.array([at])
        atoms[f"v{axis}"] = np.zeros(1)
    atoms["vx"] = np.array([0.3])
    atoms["type_id"] = np.zeros(1, dtype=np.uint64)
    atoms["mass"] = np.ones(1)
    frame["atoms"] = atoms
    nodes = molpy.Block()
    nodes["x"] = np.array([5.0, 5.0 + _LENGTH])
    nodes["y"] = np.full(2, 5.0)
    nodes["z"] = np.full(2, 5.0)
    nodes["ux"] = np.zeros(2)
    nodes["ux_load"] = np.zeros(2)
    nodes["ux_held"] = np.array([0, 1], dtype=np.int32)
    frame["nodes"] = nodes
    elements = molpy.Block()
    elements["nodes"] = np.array([[0, 1]], dtype=np.uint64)
    frame["elements"] = elements
    frame.box = molpy.Box.cube(20.0)
    frame.meta["units_style"] = "lj"
    add_ties(frame, LinearSegment(), [0], [[5.0, 5.0, 5.0]])
    return frame


def _coupled_md() -> tuple[atv.md.MD, ElasticSolid, ContinuumTie]:
    solid = ElasticSolid(_DENSITY)
    solid.set_element(LinearSegment())
    solid.set_weak_form(AxialBar(_STIFFNESS))
    tie = ContinuumTie(_SPRING)
    sim = atv.md.MD(units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.5))
    sim.set_evaluator(atv.potentials.pair.LJCut(0.0, 1.0, 2.5))
    sim.set_integrator(atv.md.integrator.VelocityVerlet(_DT))
    sim.set_observer(solid)
    sim.set_observer(tie)
    return sim, solid, tie


def _verlet(x: np.ndarray, v: np.ndarray, load: float, steps: int):
    """Displacements of the atom and the free node, by velocity Verlet."""
    k = _STIFFNESS / _LENGTH
    matrix = np.array([[-_SPRING, _SPRING], [_SPRING, -_SPRING - k]])
    for _ in range(steps):
        v = v + 0.5 * _DT * (matrix @ x + [0, load]) / _MASSES
        x = x + _DT * v
        v = v + 0.5 * _DT * (matrix @ x + [0, load]) / _MASSES
    return x, v


def _assert_state(frame: molpy.Frame, x: np.ndarray, v: np.ndarray) -> None:
    atoms, nodes = frame["atoms"], frame["nodes"]
    np.testing.assert_allclose([atoms["x"][0] - 5, nodes["ux"][0]], x, atol=1e-12)
    np.testing.assert_allclose([atoms["vx"][0], nodes["vx"][0]], v, atol=1e-12)


def test_solid_moves_through_split_runs() -> None:
    """Two calls carry on one trajectory, the second under a new load."""
    frame = _bar_frame()
    sim, solid, tie = _coupled_md()
    x, v = _verlet(np.zeros(2), np.array([0.3, 0.0]), 0.0, 70)
    sim.run(frame, 70)
    _assert_state(frame, x, v)

    nodes = frame["nodes"]
    nodes["ux_load"] = np.array([0.4, 0.0])
    frame["nodes"] = nodes
    k = _STIFFNESS / _LENGTH
    x, v = _verlet(x, v, 0.4, 50)
    sim.run(frame, 50)
    _assert_state(frame, x, v)
    assert tie.last_energy == pytest.approx(0.5 * _SPRING * (x[0] - x[1]) ** 2)
    assert solid.last_energy == pytest.approx(0.5 * k * x[1] ** 2 - 0.4 * x[1])
    assert solid.last_kinetic_energy == pytest.approx(0.5 * _MASSES[1] * v[1] ** 2)


def test_edited_displacement_is_taken_up() -> None:
    frame = _bar_frame()
    sim, _, _ = _coupled_md()
    sim.run(frame, 10)
    nodes, atoms = frame["nodes"], frame["atoms"]
    x = np.array([atoms["x"][0] - 5, 0.1])
    v = np.array([atoms["vx"][0], nodes["vx"][0]])
    nodes["ux"] = np.array([0.1, 0.0])
    frame["nodes"] = nodes
    x, v = _verlet(x, v, 0.0, 20)
    sim.run(frame, 20)
    _assert_state(frame, x, v)


def test_other_units_are_refused() -> None:
    frame = _bar_frame()
    frame.meta["units_style"] = "metal"
    sim, _, _ = _coupled_md()
    with pytest.raises(ValueError, match="units of the run"):
        sim.run(frame, 1)


def test_ties_of_uneven_width_are_refused() -> None:
    frame = _bar_frame()
    ties = frame["ties"]
    ties["weights"] = np.array([[1.0, 0.0, 0.0]])
    frame["ties"] = ties
    sim, _, _ = _coupled_md()
    with pytest.raises(ValueError, match="same width"):
        sim.run(frame, 1)


def test_ties_reproduce_points_in_a_hexahedron() -> None:
    """The weights interpolate the node positions back to the points."""
    element = QuadraticHexahedron()
    position = element.nodes() * [2.0, 1.0, 3.0]
    frame = molpy.Frame()
    nodes = molpy.Block()
    for d, axis in enumerate("xyz"):
        nodes[axis] = position[:, d].copy()
    frame["nodes"] = nodes
    elements = molpy.Block()
    elements["nodes"] = np.arange(20, dtype=np.uint64)[None, :]
    frame["elements"] = elements
    points = np.array([[0.3, 0.4, 3.0], [1.7, 0.9, 0.2]])
    add_ties(frame, element, [7, 4], points)
    ties = frame["ties"]
    np.testing.assert_array_equal(ties["atom"], [7, 4])
    at = np.einsum("ta,tad->td", ties["weights"], position[ties["nodes"]])
    np.testing.assert_allclose(at, points, atol=1e-13)
    with pytest.raises(ValueError, match="already has ties"):
        add_ties(frame, element, [7], points[:1])
