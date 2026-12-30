"""Point contact on a square pyramid, through the public MD entry point."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_FEM", "ATV_BUILD_MD", "ATV_BUILD_POTENTIALS")

_X = np.array([[4, 4, 10], [8, 4, 10], [8, 8, 10], [4, 8, 10], [6, 6, 6]], dtype=float)
_NORMAL = np.array([1, 1, 8])


def test_stiffness_is_read_only():
    contact = atv.multiscale.ContinuumContact(stiffness=3.75)
    assert contact.stiffness == 3.75
    with pytest.raises(AttributeError):
        contact.stiffness = 4.0


def _vectors(block, prefix):
    return np.column_stack([block[prefix + axis] for axis in "xyz"])


def test_contact_pushes_atom_and_face():
    # Exact harmonic gradient (rational arithmetic, Python 3.12.3 fractions).
    # The atom sits N/64 below its projection on the surface z=10-(x+y)/8.
    frame = molpy.Frame()
    atoms, nodes, elements = molpy.Block(), molpy.Block(), molpy.Block()
    for d, axis in enumerate("xyz"):
        atoms["v" + axis] = np.array([(-1.0, 0.0, 0.125)[d]])
        nodes[axis] = _X[:, d].copy()
        nodes["v" + axis] = np.full(5, 0.125 if d == 2 else 0.0)
        nodes["u" + axis + "_load"] = np.zeros(5)
        nodes["u" + axis + "_held"] = np.zeros(5, dtype=np.int32)
    atoms["type_id"] = np.zeros(1, dtype=np.uint64)
    atoms["mass"] = np.ones(1)
    elements["nodes"] = np.array([[0, 2, 1, 4], [0, 3, 2, 4]], dtype=np.uint64)
    frame["atoms"], frame["nodes"], frame["elements"] = atoms, nodes, elements
    frame.box = molpy.Box.cube(20.0)
    frame.meta["units_style"] = "lj"
    solid = atv.multiscale.ElasticSolid(density=3 / 8)
    solid.set_element(atv.finite_element.LinearTetrahedron())
    solid.set_weak_form(atv.finite_element.Elasticity(2.0, 0.25))
    contact = atv.multiscale.ContinuumContact(stiffness=8.0)
    sim = atv.md.MD(units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.5))
    sim.set_evaluator(atv.potentials.pair.LJCut(0.0, 1.0, 2.5))
    sim.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
    sim.set_observer(solid)
    sim.set_observer(contact)

    atoms, nodes = frame["atoms"], frame["nodes"]
    point = np.array([7, 6, 10 - 5 / 8]) - _NORMAL / 64
    u = np.zeros((5, 3))
    u[:, 2] = -(_X[:, 0] + _X[:, 1] - 8) / 8
    for d, axis in enumerate("xyz"):
        atoms[axis] = point[d : d + 1]
        nodes["u" + axis] = u[:, d].copy()
    frame["atoms"], frame["nodes"] = atoms, nodes
    sim.run(frame, 0)
    energy, force = 33 / 512, _NORMAL / 8
    assert contact.last_energy == pytest.approx(energy, rel=1e-8, abs=1e-14)
    assert frame.meta["energy"] - solid.last_energy == pytest.approx(energy, rel=1e-8, abs=1e-14)
    np.testing.assert_allclose(_vectors(frame["atoms"], "f")[0], force, rtol=1e-8, atol=1e-14)
    loads = -np.outer([2, 2, 4, 0, 0], force) / 8
    np.testing.assert_allclose(_vectors(frame["nodes"], "f"), loads, rtol=1e-8, atol=1e-14)
