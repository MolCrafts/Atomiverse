"""A constant force through Evaluate and across a tilted cell face in MD."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), periodic prism and initial
# conditions below. Type 1 fix addforce 0.5 -0.25 0.125, fix_modify energy yes
# virial no/yes, pair_style zero 2.5, nve, dt=0.02, thermo_modify norm no.
# Metal run 0 and lj runs 0,1,3 or 4. Rows give pe = f_pull, work, gathered x
# of IDs 1 and 2, and compute pressure NULL fix times V/nktv2p when enabled
# (metal 1.6021765e6, lj 1). Disabled gives six zeros. ID 3 stays at rest.
_PINS = {
    0: (-14.49875, 0.0, [5, 6, 15.99, 11, 8, 3], [18.5, -8.375, 4.37375, 16.75, 17.495, -8.7475]),
    1: (
        -14.50138125,
        0.00263125,
        [7.0001, 4.49995, 0.010025, 11.0001, 7.99995, 3.000025],
        [18.5001, -8.374975, 4.37625625, 16.74995, 17.505025, -8.7525125],
    ),
    4: (
        -14.51085,
        0.0121,
        [7.0016, 4.4992, 0.0704, 11.0016, 7.9992, 3.0004],
        [18.5016, -8.3746, 4.38385, 16.7492, 17.5354, -8.7677],
    ),
}


def _frame(units):
    frame = molpy.Frame()
    frame.meta["units_style"] = units
    frame.box = molpy.Box(molpy.core.Cell.matrix([[20, 3, -2], [0, 18, 1.5], [0, 0, 16]]))
    atoms = molpy.Block()
    atoms.insert("tag", np.array([1, 2, 3], dtype=np.int32))
    atoms.insert("type_id", np.array([1, 1, 2], dtype=np.uint64))
    atoms.insert("mass", np.ones(3))
    for axis, xyz, images in zip(
        "xyz", ([5, 11, 9], [6, 8, 12], [15.99, 3, 7]), ([-1, 2, -1], [2, -1, -2], [-1, 2, 1]), strict=True
    ):
        atoms.insert(axis, np.array(xyz, dtype=float))
        atoms.insert("i" + axis, np.array(images, dtype=np.int32))
        atoms.insert("v" + axis, np.array([axis == "z", 0, 0], dtype=float))
    frame["atoms"] = atoms
    return frame


def _check(frame, pull, step):
    energy, work, positions, stress = _PINS[step]
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(atoms["tag"][order], [1, 2, 3])
    x, image, force = (np.column_stack([atoms[p + axis] for axis in "xyz"])[order].ravel() for p in ("", "i", "f"))
    np.testing.assert_allclose(x, [*positions, 9, 12, 7], rtol=1e-10, atol=1e-10)
    np.testing.assert_array_equal(image, [-1, 2, 0 if step else -1, 2, -1, 2, -1, -2, 1])
    np.testing.assert_allclose(force[:6], [0.5, -0.25, 0.125] * 2, rtol=1e-8, atol=0)
    np.testing.assert_allclose(force[6:], 0, rtol=0, atol=1e-10)
    np.testing.assert_allclose([frame.meta["energy"], pull.last_energy], energy, rtol=1e-8, atol=0)
    np.testing.assert_allclose(_PINS[0][0] - pull.last_energy, work, rtol=0, atol=1e-10)
    np.testing.assert_allclose(frame.meta["stress"], stress if pull.virial else np.zeros(6), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("virial", [False, True])
def test_evaluate_tilted_images(virial):
    frame = _frame("metal")
    pull = atv.md.FixAddForce(0.5, -0.25, 0.125, type_id=1, virial=virial)
    assert pull.virial is virial
    atv.Evaluate(units="metal").set_evaluator(pull).run(frame)
    _check(frame, pull, 0)


@pytest.mark.parametrize("virial", [False, True])
@pytest.mark.parametrize("chunks", [(0, 1, 3), (4,)])
def test_run_across_tilted_face(virial, chunks):
    frame = _frame("lj")
    pull = atv.md.FixAddForce(0.5, -0.25, 0.125, 1, virial=virial)
    sim = atv.md.MD(units="lj")
    sim.set_integrator(atv.md.integrator.VelocityVerlet(0.02))
    sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.01))
    sim.set_evaluator(pull)
    step = 0
    for count in chunks:
        sim.run(frame, count)
        step += count
        _check(frame, pull, step)


def test_configuration():
    pull = atv.md.FixAddForce(0, 0, 0, 1)
    assert not pull.virial
    pull.set_force(0.5, -0.25, 0.125)
    assert (pull.Fx, pull.Fy, pull.Fz, pull.type_id) == (0.5, -0.25, 0.125, 1)
    with pytest.raises(AttributeError):
        pull.virial = True
