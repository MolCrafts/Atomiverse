"""Point contact on a moving square pyramid, through the public MD entry point."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_FEM", "ATV_BUILD_MD", "ATV_BUILD_POTENTIALS")

_X = np.array([[4, 4, 10], [8, 4, 10], [8, 8, 10], [4, 8, 10], [6, 6, 6]], dtype=float)
_NORMAL = np.array([1, 1, 8])


def _pyramid():
    frame = molpy.Frame()
    atoms, nodes, elements = molpy.Block(), molpy.Block(), molpy.Block()
    for d, axis in enumerate("xyz"):
        atoms[axis] = np.array([(6.125, 6.0, 9.875)[d]])
        atoms["v" + axis] = np.array([(-1.0, 0.0, 0.125)[d]])
        nodes[axis] = _X[:, d].copy()
        nodes["v" + axis] = np.full(5, 0.125 if d == 2 else 0.0)
        nodes["u" + axis] = np.zeros(5)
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
    return frame, sim, solid, contact


def _vectors(block, prefix):
    return np.column_stack([block[prefix + axis] for axis in "xyz"])


def test_contact_slides_across_seam_and_releases():
    # Exact harmonic gradient (rational arithmetic, Python 3.12.3 fractions).
    # The surface z=10-(x+y)/8 in local coordinates moves by h*N/64.
    # The atom starts N/64 below the projection in the unshifted plane.
    frame, sim, solid, contact = _pyramid()
    for x, h, energy, fz, eighths in (
        (3, 0, 33 / 512, 1, [2, 2, 4, 0, 0]),
        (2.5, 0, 33 / 512, 1, [3, 1, 4, 0, 0]),
        (2, 0, 33 / 512, 1, [4, 0, 4, 0, 0]),
        (1.5, 0, 33 / 512, 1, [4, 0, 3, 1, 0]),
        (1.5, 1, 33 / 128, 2, [4, 0, 3, 1, 0]),
        (1.5, -1, 0, 0, [4, 0, 3, 1, 0]),
        (1.5, -2, 0, 0, [4, 0, 3, 1, 0]),
    ):
        atoms, nodes = frame["atoms"], frame["nodes"]
        point = np.array([4 + x, 6, 10 - (x + 2) / 8]) - _NORMAL / 64
        u = np.tile(h * _NORMAL / 64, (5, 1))
        u[:, 2] -= (_X[:, 0] + _X[:, 1] - 8) / 8
        for d, axis in enumerate("xyz"):
            atoms[axis] = point[d : d + 1]
            nodes["u" + axis] = u[:, d].copy()
        frame["atoms"], frame["nodes"] = atoms, nodes
        sim.run(frame, 0)
        force = fz * _NORMAL / 8
        loads = -np.outer(eighths, force) / 8
        atol = 1e-14 if fz else 0.0
        assert contact.last_energy == pytest.approx(energy, rel=1e-8, abs=atol)
        assert frame.meta["energy"] - solid.last_energy == pytest.approx(energy, rel=1e-8, abs=atol)
        np.testing.assert_allclose(_vectors(frame["atoms"], "f")[0], force, rtol=1e-8, atol=atol)
        np.testing.assert_allclose(_vectors(frame["nodes"], "f"), loads, rtol=1e-8, atol=atol)


def test_free_solid_conserves_momentum_through_split_runs():
    # Each volume 32/3 contributes (3/8)*(32/3)/4 = 1 to each corner.
    frame, sim, _, contact = _pyramid()
    for steps in (0, 1, 199, 500):
        sim.run(frame, steps)
        nodes = frame["nodes"]
        total = _vectors(frame["atoms"], "v")[0] + np.array([2, 1, 2, 1, 2]) @ _vectors(nodes, "v")
        np.testing.assert_allclose(total, [-1, 0, 9 / 8], rtol=0, atol=1e-13)
        if steps <= 1:
            assert nodes["fz"][1] < 0 and nodes["fz"][3] == 0
        elif steps == 199:
            assert nodes["fz"][1] == 0 and nodes["fz"][3] < 0
        else:
            assert contact.last_energy == 0
            np.testing.assert_array_equal(_vectors(nodes, "f"), 0)
