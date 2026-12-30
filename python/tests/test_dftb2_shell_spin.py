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


@pytest.fixture
def triplet():
    d = atv.semiempirical.DFTB2(
        atv.semiempirical.DftbSkSet.mio, boundary=atv.semiempirical.DftbBoundary.cluster, multiplicity=3
    )
    d.set_spin(atv.semiempirical.kDftbSpinConstantsPbeHa, shell_resolved=True)
    return d


def test_run_triplet_oxygen_has_equal_atomic_spins(triplet):
    d = triplet
    d.calc_energy(molecule(8, 1.21))
    assert d.last_mulliken_spin() == pytest.approx([1.0, 1.0], abs=1e-8)


@pytest.mark.parametrize("entry", ["ss", "sp"])
def test_shell_spin_uses_non_pp_constants(entry):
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
    if entry == "ss":
        ss += 0.01
    else:
        sp += 0.005
    changed = atv.semiempirical.DftbSpinConstant(7, nitrogen.n_shell, [[ss, sp], [sp, pp]])
    table = [changed if row.z == 7 else row for row in table]
    d.set_spin(table, shell_resolved=True)
    assert np.max(abs(d.calc_forces(frame) - f)) > 1e-9
    assert abs(d.last_energy() - energy) > 1e-9
    d.set_spin(atv.semiempirical.kDftbSpinConstantsPbeHa)
    d.calc_forces(frame)
    assert d.last_energy() == pytest.approx(collapsed, abs=1e-10)


def test_cluster_forces_ignore_periodic_images(triplet):
    d = triplet
    frame = molecule(8, 1.21)
    forces = d.calc_forces(frame).copy()
    energy = d.last_energy()
    frame.box = molpy.Box.cube(4.0)
    np.testing.assert_array_equal(d.calc_forces(frame), forces)
    assert d.last_energy() == energy


def test_residual_includes_shell_changes_at_zero_charge_transfer(triplet):
    d = triplet
    d.set_convergence(0.01)
    d.calc_energy(molecule(8, 1.21))
    assert d.last_scc_iterations() == 1
    assert np.abs(d.last_charges()).max() < 1e-12
    assert 1e-5 < d.last_scc_residual() <= d.tol
