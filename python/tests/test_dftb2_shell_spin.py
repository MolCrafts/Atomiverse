"""Public molecular shell spin options."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv


def molecule(z, distance):
    frame = molpy.Frame(
        {
            "atoms": {
                "atomic_number": np.array([z, 8], dtype=np.uint32),
                "x": np.array([0.0, distance]),
                "y": np.zeros(2),
                "z": np.zeros(2),
            }
        }
    )
    frame.box = molpy.Box.cube(20.0)
    frame.meta["units_style"] = "metal"
    return frame


def test_run_triplet_oxygen_has_equal_atomic_spins():
    d = atv.semiempirical.DFTB2(
        atv.semiempirical.DftbSkSet.mio, boundary=atv.semiempirical.DftbBoundary.cluster, multiplicity=3
    )
    d.set_spin(atv.semiempirical.kDftbSpinConstantsPbeHa, shell_resolved=True)
    d.calc_energy(molecule(8, 1.21))
    assert d.last_mulliken_spin() == pytest.approx([1.0, 1.0], abs=1e-8)


def test_shell_spin_uses_non_pp_constants():
    frame = molecule(7, 1.20)
    d = atv.semiempirical.DFTB2(
        atv.semiempirical.DftbSkSet.mio, boundary=atv.semiempirical.DftbBoundary.cluster, multiplicity=2
    )
    d.set_predictor(1)
    d.set_spin(atv.semiempirical.kDftbSpinConstantsPbeHa)
    d.set_convergence(1e-10)
    d.calc_forces(frame)
    collapsed = d.last_energy()
    d.set_spin(d.spin_w_ha, shell_resolved=True)
    f = d.calc_forces(frame).copy()
    energy = d.last_energy()
    assert abs(energy - collapsed) > 1e-7
    assert sum(d.last_mulliken_spin()) == pytest.approx(1, abs=1e-10)
    assert d.last_scc_residual() <= d.tol
    table = d.spin_w_ha
    nitrogen = next(row for row in table if row.z == 7)
    (ss, sp), (_, pp) = nitrogen.w_ha
    sp += 0.005
    changed = atv.semiempirical.DftbSpinConstant(7, nitrogen.n_shell, [[ss, sp], [sp, pp]])
    table = [changed if row.z == 7 else row for row in table]
    d.set_spin(table, shell_resolved=True)
    assert np.max(abs(d.calc_forces(frame) - f)) > 1e-9
    assert abs(d.last_energy() - energy) > 1e-9
    d.set_spin(atv.semiempirical.kDftbSpinConstantsPbeHa)
    d.calc_forces(frame)
    assert d.last_energy() == pytest.approx(collapsed, abs=1e-10)


def test_threeob_spin_forces_and_missing_constants():
    se = atv.semiempirical
    method = se.DFTB2(se.DftbSkSet.threeob, boundary=se.DftbBoundary.cluster, multiplicity=2)
    frame = molecule(7, 1.15)
    with pytest.raises(ValueError, match="spin constants"):
        method.calc_forces(frame)
    for resolved in (False, True):
        method.set_spin(se.kDftbSpinConstantsPbeHa, shell_resolved=resolved)
        forces = method.calc_forces(frame)
        assert method.shell_resolved_spin is resolved
        assert np.isfinite(method.last_energy()) and frame.meta["energy"] == method.last_energy()
        assert len(method.last_mulliken_spin()) == 2
        assert method.last_electron_count() > 0
        assert not method.last_occupations().size
        np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())
        np.testing.assert_array_equal(np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"]), forces)
