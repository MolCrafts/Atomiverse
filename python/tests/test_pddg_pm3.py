"""Public PDDG/PM3 Frame calls."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv


def test_pddg_pm3_frame():
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([1, 1], dtype=np.uint64))
    atoms.insert("x", np.array([0.0, 0.78]))
    atoms.insert("y", np.zeros(2))
    atoms.insert("z", np.zeros(2))
    frame["atoms"] = atoms
    method = atv.semiempirical.PDDGPM3()
    result = method.calc_energy(frame)
    assert isinstance(result, atv.semiempirical.PDDGPM3Result)
    assert result.converged and "PDDG/PM3" in result.reference
    assert result.total_energy_ev == method.last_energy()
    np.testing.assert_array_equal(result.mulliken_charges, frame["atoms"]["charge"])
    forces = method.calc_forces(frame)
    assert forces.shape == (2, 3)
    assert np.isfinite(method.last_result().heat_of_formation_kcal_mol)
    for axis, key in enumerate(("fx", "fy", "fz")):
        np.testing.assert_array_equal(forces[:, axis], frame["atoms"][key])


def test_pddg_pm3_rejects_unsupported_states():
    with pytest.raises(ValueError, match="neutral"):
        atv.semiempirical.PDDGPM3(charge=1)
    with pytest.raises(ValueError, match="singlet"):
        atv.semiempirical.PDDGPM3(multiplicity=3)
    with pytest.raises(ValueError, match="unavailable"):
        atv.semiempirical.PDDGPM3(device="cuda")
