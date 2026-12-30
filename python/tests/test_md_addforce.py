"""A constant force through Evaluate with images of a tilted cell."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), metal, periodic prism and state
# below. Type 1 fix addforce 0.5 -0.25 0.125, fix_modify energy yes virial yes,
# pair_style zero 2.5, run 0. pe = f_pull and compute pressure NULL fix times
# V/nktv2p (1.6021765e6).
_ENERGY = -14.49875
_STRESS = [18.5, -8.375, 4.37375, 16.75, 17.495, -8.7475]


def _frame():
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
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


@pytest.mark.parametrize("virial", [False, True])
def test_evaluate_tilted_images(virial):
    frame = _frame()
    pull = atv.md.FixAddForce(0.5, -0.25, 0.125, type_id=1, virial=virial)
    assert pull.virial is virial
    atv.Evaluate(units="metal").set_evaluator(pull).run(frame)
    atoms = frame["atoms"]
    np.testing.assert_array_equal(atoms["tag"], [1, 2, 3])
    force = np.column_stack([atoms["f" + axis] for axis in "xyz"])
    np.testing.assert_allclose(force, [[0.5, -0.25, 0.125]] * 2 + [[0, 0, 0]], rtol=1e-8, atol=0)
    np.testing.assert_allclose([frame.meta["energy"], pull.last_energy], _ENERGY, rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], _STRESS if virial else np.zeros(6), rtol=1e-10, atol=1e-10)


def test_configuration():
    pull = atv.md.FixAddForce(0, 0, 0, 1)
    assert not pull.virial
    pull.set_force(0.5, -0.25, 0.125)
    assert (pull.Fx, pull.Fy, pull.Fz, pull.type_id) == (0.5, -0.25, 0.125, 1)
    with pytest.raises(AttributeError):
        pull.virial = True
