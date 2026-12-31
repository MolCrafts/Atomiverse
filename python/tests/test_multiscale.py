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
    x, v = _verlet(np.zeros(2), np.array([0.3, 0.0]), 0.0, 6)
    sim.run(frame, 6)
    _assert_state(frame, x, v)

    nodes = frame["nodes"]
    nodes["ux_load"] = np.array([0.4, 0.0])
    frame["nodes"] = nodes
    k = _STIFFNESS / _LENGTH
    x, v = _verlet(x, v, 0.4, 4)
    sim.run(frame, 4)
    _assert_state(frame, x, v)
    assert tie.last_energy == pytest.approx(0.5 * _SPRING * (x[0] - x[1]) ** 2)
    assert solid.last_energy == pytest.approx(0.5 * k * x[1] ** 2 - 0.4 * x[1])
    assert solid.last_kinetic_energy == pytest.approx(0.5 * _MASSES[1] * v[1] ** 2)


def test_edited_displacement_is_taken_up() -> None:
    frame = _bar_frame()
    sim, _, _ = _coupled_md()
    sim.run(frame, 3)
    nodes, atoms = frame["nodes"], frame["atoms"]
    x = np.array([atoms["x"][0] - 5, 0.1])
    v = np.array([atoms["vx"][0], nodes["vx"][0]])
    nodes["ux"] = np.array([0.1, 0.0])
    frame["nodes"] = nodes
    x, v = _verlet(x, v, 0.0, 3)
    sim.run(frame, 3)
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


def test_surface_ties_on_nodes_only_reject_ambiguous_faces_atomically():
    frame = molpy.Frame()
    nodes = molpy.Block()
    for axis, values in zip("xyz", ([0, 1, 0], [0, 0, 1], [0, 0, 0]), strict=True):
        nodes[axis] = np.tile(np.array(values, dtype=float), 2)
    frame["nodes"] = nodes
    add = atv.multiscale.add_surface_ties
    points = [[0.25, 0.5, 0]]
    with pytest.raises(ValueError, match="conflicting"):
        add(frame, [[0, 1, 2], [3, 4, 5]], [7], points)
    assert "ties" not in frame
    add(frame, [[2, 1, 0]], [7], points)
    with pytest.raises(ValueError, match="already has ties"):
        add(frame, [[3, 4, 5]], [7], points)
    np.testing.assert_array_equal(frame["ties"]["nodes"], [[0, 1, 2]])
    np.testing.assert_array_equal(frame["ties"]["weights"], [[0.25, 0.25, 0.5]])


def test_mixed_surface_reactions_in_static_and_moving_solids():
    """Hooke reactions on a fixed, warped brick. The atom order reverses the tie order."""
    element = atv.finite_element.LinearHexahedron()
    position = element.nodes() * 2.0 + 5.0
    position[6, 2] += 0.5
    # Triangle (0, 1, 5) and top face (4, 5, 6, 7) at (u, v) = (1/4, 1/2).
    h = np.array([[2, 2, 0, 0, 0, 4, 0, 0], [0, 0, 0, 0, 3, 1, 1, 3]]) / 8
    sites = h @ position
    gap = np.array([[1, -2, 3], [-3, 1, 2]]) / 16
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(20.0)
    frame.meta["units_style"] = "lj"
    atoms, nodes, elements = molpy.Block(), molpy.Block(), molpy.Block()
    for d, axis in enumerate("xyz"):
        atoms[axis] = (sites + gap)[:, d].copy()
        atoms["v" + axis] = np.zeros(2)
        nodes[axis] = position[:, d].copy()
        nodes["u" + axis] = np.zeros(8)
        nodes["u" + axis + "_held"] = np.ones(8, dtype=np.int32)
        nodes["u" + axis + "_load"] = np.zeros(8)
    atoms["mass"] = np.ones(2)
    atoms["tag"] = np.array([41, 17], dtype=np.int32)
    atoms["type_id"] = np.zeros(2, dtype=np.uint64)
    elements["nodes"] = np.arange(8, dtype=np.uint64)[None, :]
    frame["atoms"], frame["nodes"], frame["elements"] = atoms, nodes, elements
    faces = [[4, 5, 6, 7], [0, 1, 5]]
    with pytest.raises(ValueError, match="unknown atom"):
        atv.multiscale.add_surface_ties(frame, faces, [17, 99], sites[::-1])
    assert "ties" not in frame
    atv.multiscale.add_surface_ties(frame, faces, [17, 41], sites[::-1])
    ties = frame["ties"]
    np.testing.assert_array_equal(ties["atom"], [17, 41])
    np.testing.assert_array_equal(ties["nodes"], [[4, 5, 6, 7], [0, 1, 5, 0]])
    np.testing.assert_allclose(ties["weights"], np.array([[3, 1, 1, 3], [2, 2, 4, 0]]) / 8, rtol=0, atol=1e-13)

    def check_forces(atom_force, offset, energy):
        node_force = np.column_stack([frame["nodes"]["f" + d] for d in "xyz"])
        np.testing.assert_allclose(atom_force, -8 * offset, rtol=0, atol=1e-12)
        np.testing.assert_allclose(node_force, h.T @ (8 * offset), rtol=0, atol=1e-12)
        assert energy == pytest.approx(4 * np.sum(offset**2), rel=0, abs=1e-12)
        moment = np.cross(position, node_force).sum(0) + np.cross(sites + offset, atom_force).sum(0)
        np.testing.assert_allclose(moment, 0, rtol=0, atol=1e-11)
        virtual = np.arange(24).reshape(8, 3) / 16
        assert abs(np.sum(virtual * node_force) + np.sum((h @ virtual) * atom_force)) < 1e-12

    form = atv.finite_element.Elasticity(8.0, 0.25)
    problem = atv.finite_element.StaticProblem()
    problem.set_element(element)
    problem.set_weak_form(form)
    problem.set_linear_solver(atv.finite_element.BandCholesky())
    static = atv.multiscale.StaticContinuumTie(problem, 8.0)
    forces = static.calc_forces(frame)
    check_forces(forces, gap, frame.meta["energy"])

    solid, tie = ElasticSolid(1.0), ContinuumTie(8.0)
    solid.set_element(element)
    solid.set_weak_form(form)
    sim = atv.md.MD(units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.5))
    sim.set_evaluator(atv.potentials.pair.LJCut(0.0, 1.0, 2.5))
    sim.set_integrator(atv.md.integrator.VelocityVerlet(_DT))
    sim.set_observer(solid)
    sim.set_observer(tie)
    sim.run(frame, 1)
    # With the solid held and zero initial velocities, the drift is −k dt² gap / 2.
    current = gap * (1 - 4 * _DT**2)
    order = np.argsort(frame["atoms"]["tag"])[::-1]
    forces = np.column_stack([frame["atoms"]["f" + d] for d in "xyz"])[order]
    check_forces(forces, current, tie.last_energy)


def _projected_corner(units, dt):
    """One atom of mass 1 at a free corner with lumped mass 6 (2³/6) / 4 = 2."""
    vertices = np.array([[5, 5, 5], [7, 5, 5], [5, 7, 5], [5, 5, 7]], dtype=float)
    atoms, nodes = molpy.Block(), molpy.Block()
    for i, axis in enumerate("xyz"):
        atoms[axis] = vertices[:1, i].copy()
        atoms["v" + axis] = np.zeros(1)
        nodes[axis] = vertices[:, i].copy()
        nodes["u" + axis] = np.zeros(4)
        nodes["u" + axis + "_load"] = np.zeros(4)
        nodes["u" + axis + "_held"] = np.array([0, 1, 1, 1], dtype=np.int32)
    atoms["mass"] = np.ones(1)
    atoms["vx"] = np.array([0.75])
    atoms["tag"] = np.array([0], dtype=np.int32)
    atoms["type_id"] = np.zeros(1, dtype=np.uint64)
    nodes["ux_load"] = np.array([3.0, 0, 0, 0])
    frame = molpy.Frame()
    frame["atoms"], frame["nodes"] = atoms, nodes
    frame["elements"] = molpy.Block({"nodes": np.array([[0, 1, 2, 3]], dtype=np.uint64)})
    frame.box, frame.meta["units_style"] = molpy.Box.cube(20.0), units
    atv.multiscale.add_surface_ties(frame, [[0, 1, 2]], [0], vertices[:1])
    solid = ElasticSolid(density=6.0, coupling=atv.multiscale.SolidCoupling.MassProjection)
    solid.set_element(atv.finite_element.LinearTetrahedron())
    solid.set_weak_form(atv.finite_element.Elasticity(2.5, 0.25))
    sim = atv.md.MD(units=units)
    sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.5))
    sim.set_evaluator(atv.potentials.pair.LJCut(0.0, 1.0, 2.5))
    sim.set_integrator(atv.md.integrator.VelocityVerlet(dt))
    sim.set_observer(solid)
    return sim, solid, frame


@pytest.mark.parametrize("units", ["lj", "metal"])
def test_projection_refreshes_loads_and_velocities_before_the_first_kick(units):
    # In metal units convert (g/mol)(Å/ps)² to eV with exact SI constants.
    conversion = 1.0 if units == "lj" else 1e-3 / 6.02214076e23 * 100**2 / 1.602176634e-19
    dt = 0.01 * np.sqrt(conversion)
    sim, solid, frame = _projected_corner(units, dt)
    assert ElasticSolid(6).coupling == atv.multiscale.SolidCoupling.ExternalForces
    assert solid.coupling == atv.multiscale.SolidCoupling.MassProjection
    sim.run(frame, 0)
    for block in ("atoms", "nodes"):
        assert frame[block]["vx"][0] == pytest.approx(0.25, abs=1e-14)
    assert frame.meta["kinetic"] == pytest.approx(0.5 * conversion * 0.25**2, abs=1e-14)
    assert solid.last_kinetic_energy == pytest.approx(conversion * 0.25**2, abs=1e-14)
    assert frame["atoms"]["fx"][0] == pytest.approx(1, abs=1e-14)
    assert frame["nodes"]["fx"][0] == pytest.approx(-1, abs=1e-14)

    frame["nodes"]["ux_load"] = np.array([-6.0, 0, 0, 0])
    sim.run(frame, 0)
    assert frame["atoms"]["fx"][0] == pytest.approx(-2, abs=1e-14)
    assert frame["nodes"]["fx"][0] == pytest.approx(2, abs=1e-14)
    frame["nodes"]["vx"] = np.array([0.625, 0, 0, 0])
    sim.run(frame, 1)
    # Shared velocity (0.25 + 2 × 0.625) / 3 = 0.5 and acceleration −6 / 3.
    dx = 0.5 * dt - dt**2 / conversion
    assert frame["atoms"]["x"][0] == pytest.approx(5 + dx, abs=1e-14)
    assert frame["nodes"]["ux"][0] == pytest.approx(dx, abs=1e-14)


def test_projection_belongs_to_one_driver_at_a_time():
    sim, solid, frame = _projected_corner("lj", _DT)
    other = atv.md.MD(units="lj")
    sim.run(frame, 0)
    with pytest.raises(ValueError, match="already attached"):
        other.set_observer(solid)
    sim.run(frame, 1)
    assert frame["nodes"]["ux"][0] == pytest.approx(0.25 * _DT + 0.5 * _DT**2, abs=1e-14)
    del sim
    other.set_observer(solid)


def test_projection_locks_the_assembled_model_until_teardown():
    sim, solid, frame = _projected_corner("lj", _DT)
    sim.run(frame, 0)
    with pytest.raises(RuntimeError, match="active projection"):
        solid.set_weak_form(atv.finite_element.Elasticity(25.0, 0.25))
    with pytest.raises(RuntimeError, match="active projection"):
        solid.set_element(LinearSegment())
    frame["nodes"]["ux_load"] = np.array([-6.0, 0, 0, 0])
    sim.run(frame, 0)
    assert frame["atoms"]["fx"][0] == pytest.approx(-2.0, abs=1e-14)
    del sim
    solid.set_element(atv.finite_element.LinearTetrahedron())
    solid.set_weak_form(atv.finite_element.Elasticity(25.0, 0.25))


@pytest.mark.parametrize(
    "corner, offset, speed, translation, valid",
    [
        (3.0, 4.99, 2.0, 0.0, False),  # relative image changes without wrapping
        (5.0, 4.99, 2.0, 0.0, False),  # relative image changes while wrapping
        (8.0, 1.99, 2.0, 0.0, True),  # one atom wraps, same relative image
        (9.99, 1.0, 0.0, 2.0, True),  # the whole solid crosses a box face
    ],
)
def test_projection_checks_the_nearest_image_after_drift(corner, offset, speed, translation, valid):
    # Masses (1, 2) leave offsets (r, -r/2) and rates (v, -v/2) unconstrained.
    # A switch by just one atom changes the projected position moment by a box length.
    sim, _solid, template = _projected_corner("lj", _DT)
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(10.0)
    frame.meta["units_style"] = "lj"
    frame["elements"], frame["nodes"] = template["elements"], template["nodes"]
    nodes = frame["nodes"]
    nodes["x"] = nodes["x"] + corner - 5.0
    nodes["ux_held"] = np.zeros(4, dtype=np.int32)
    nodes["ux_load"] = np.zeros(4)
    nodes["vx"] = np.full(4, translation)
    atoms = molpy.Block()
    for axis in "xyz":
        atoms[axis] = np.full(2, 5.0)
        atoms["v" + axis] = np.zeros(2)
    atoms["x"] = corner + np.array([offset, -offset / 2])
    atoms["vx"] = translation + np.array([speed, -speed / 2])
    atoms["mass"] = np.array([1.0, 2.0])
    atoms["type_id"] = np.zeros(2, dtype=np.uint64)
    atoms["tag"] = np.array([0, 1], dtype=np.int32)
    frame["atoms"] = atoms
    atv.multiscale.add_surface_ties(frame, [[0, 1, 2]], [0, 1], [[corner, 5.0, 5.0]] * 2)
    sim.run(frame, 0)
    if not valid:
        with pytest.raises(ValueError, match="positions do not match"):
            sim.run(frame, 1)
        return
    sim.run(frame, 1)
    gap = frame["atoms"]["x"] - (corner + frame["nodes"]["ux"][0])
    gap -= 10 * np.rint(gap / 10)
    assert gap @ frame["atoms"]["mass"] == pytest.approx(0.0, abs=1e-12)
    frame["nodes"]["ux_load"] = np.array([1.0, 0, 0, 0])
    sim.run(frame, 0)
    assert frame["nodes"]["fx"][0] == pytest.approx(-0.6, abs=1e-12)


@pytest.mark.parametrize("edit", ["position", "atom_velocity", "node_velocity"])
def test_projection_resumes_from_restored_inputs_after_a_rejected_edit(edit):
    sim, _solid, frame = _projected_corner("lj", _DT)
    sim.run(frame, 0)
    original = [
        (b, k, frame[b][k].copy()) for b, k in (("atoms", "x"), ("atoms", "vx"), ("nodes", "vx"), ("nodes", "ux_load"))
    ]
    if edit == "position":
        frame["atoms"]["x"] = np.array([5.5])
    elif edit == "atom_velocity":
        frame["atoms"]["vx"] = np.array([np.nan])
    else:
        frame["nodes"]["vx"] = np.array([0.75, 0, 0, 0])
        frame["nodes"]["ux_load"] = np.array([np.nan, 0, 0, 0])
    with pytest.raises(ValueError, match=r"do not match|nonfinite"):
        sim.run(frame, 0)
    for block, key, values in original:
        frame[block][key] = values
    sim.run(frame, 1)
    dx = 0.25 * _DT + 0.5 * _DT**2
    assert frame["atoms"]["x"][0] == pytest.approx(5 + dx, abs=1e-14)
    assert frame["nodes"]["ux"][0] == pytest.approx(dx, abs=1e-14)


@pytest.mark.parametrize("key", ["uy_load", "vy", "uy"])
def test_projection_rejects_nonfinite_inputs_away_from_the_tied_corner(key):
    sim, _solid, frame = _projected_corner("lj", _DT)
    sim.run(frame, 0)
    frame["nodes"]["uy_held"] = np.array([0, 0, 1, 1], dtype=np.int32)
    frame["nodes"][key] = np.array([0.0, np.nan, 0, 0])
    with pytest.raises(ValueError, match="nonfinite"):
        sim.run(frame, 0)


@pytest.mark.parametrize("block, key", [("ties", "atom"), ("nodes", "ux")])
def test_projection_rejects_a_changed_interface_without_resetting_time(block, key):
    sim, _solid, frame = _projected_corner("lj", _DT)
    sim.run(frame, 7)
    saved = frame[block][key].copy()
    frame[block][key][0] += 1
    with pytest.raises(ValueError, match="fresh Frame"):
        sim.run(frame, 0)
    assert sim.time == pytest.approx(7 * _DT)
    frame[block][key] = saved
    sim.run(frame, 2)
    assert sim.time == pytest.approx(9 * _DT)
