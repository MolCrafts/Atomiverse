"""DFTB3 energy, charge and force publication on a Frame.

See test_dftb3_damping.py for hydrogen damping and test_dftb3_evaluators.py
and test_dftb3_path.py for live evaluators.
"""

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
import molpy
from _dftb3 import _molecule
from _dftb3 import water as water


def test_forces_overwrite_and_run_preserves_force_columns(water):
    method = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob)
    method.set_hubbard_derivatives(atv.semiempirical.k3obHubbardDerivsHa)
    method.set_convergence(1e-10)
    method.set_max_iter(200)
    method.set_mixing(0.65)
    force = method.calc_forces(water)
    assert force.shape == (3, 3)
    assert np.linalg.norm(force) > 0.1
    assert water["atoms"]["charge"][0] < 0
    energy = water.meta["energy"]
    np.testing.assert_allclose(method.calc_forces(water), force, atol=1e-9)
    method.calc_energy(water)
    assert water.meta["energy"] == pytest.approx(energy, abs=1e-10)
    assert 0 < method.last_scc_iterations() <= method.max_iter
    assert method.last_scc_residual() < method.tol
    for i, axis in enumerate("xyz"):
        np.testing.assert_allclose(water["atoms"]["f" + axis], force[:, i], atol=1e-7)


@pytest.mark.parametrize(
    "units, boundary",
    [("metal", atv.semiempirical.DftbBoundary.lattice), ("real", atv.semiempirical.DftbBoundary.cluster)],
)
def test_evaluate_publishes_energy_charges_and_forces_for_six_waters(water, units, boundary):
    atoms = molpy.Block()
    for key in ("atomic_number", "x", "y", "z"):
        values = np.tile(water["atoms"][key], 6)
        if key == "x":
            values += np.repeat(np.arange(6) * 5.0, 3)
        atoms.insert(key, values)
    frame = molpy.Frame()
    frame.meta["units_style"] = units
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(40.0)
    method = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob, boundary)
    method.set_hubbard_derivatives(atv.semiempirical.k3obHubbardDerivsHa)
    atv.Evaluate(units=units).set_evaluator(method).run(frame)
    energy = frame.meta["energy"]
    charges = np.array(frame["atoms"]["charge"])
    forces = np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])
    expected = method.calc_forces(frame)
    assert energy == pytest.approx(frame.meta["energy"], abs=1e-10)
    np.testing.assert_allclose(charges, frame["atoms"]["charge"], atol=1e-10)
    np.testing.assert_allclose(forces, expected, atol=1e-9)


def test_thermal_cluster():
    se = atv.semiempirical
    frame = _molecule([1, 1], [[0.0, 0.0, 0.0], [3.5, 0.0, 0.0]])
    frame.meta["units_style"] = "real"
    method = se.DFTB3(se.DftbSkSet.threeob, electronic_temperature=300)
    assert method.electronic_temperature == 300
    assert method.calc_forces(frame).shape == (2, 3)
    assert method.last_occupations().shape == (2,)
    assert method.last_electron_count() == pytest.approx(method.last_occupations().sum())
    assert method.last_entropy() > 0
    assert method.last_internal_energy() > method.last_energy() == pytest.approx(frame.meta["energy"])
    with pytest.raises(ValueError, match="zero electronic temperature"):
        method.td_casida(frame, 1)
    cold = se.DFTB3(se.DftbSkSet.threeob, se.DftbBoundary.cluster, electronic_temperature=0.0)
    cold.calc_energy(frame)
    assert cold.last_internal_energy() == cold.last_energy()
    for invalid in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="electronic_temperature"):
            se.DFTB3(se.DftbSkSet.threeob, electronic_temperature=invalid)
    with pytest.raises(ValueError, match="cluster"):
        se.DFTB3(se.DftbSkSet.threeob, se.DftbBoundary.lattice, electronic_temperature=300)


def test_open_shell_threeob():
    se = atv.semiempirical
    frame = _molecule([8, 1], [[0.0, 0.0, 0.0], [0.98, 0.0, 0.0]])
    method = se.DFTB3(se.DftbSkSet.threeob, multiplicity=2)
    assert method.multiplicity == 2
    with pytest.raises(ValueError, match="set_spin"):
        method.calc_forces(frame)
    for resolved in (False, True):
        method.set_spin(se.kDftbSpinConstantsPbeHa, shell_resolved=resolved)
        assert method.shell_resolved_spin is resolved
        assert len(method.spin_w_ha) == len(se.kDftbSpinConstantsPbeHa)
        assert not method.last_mulliken_spin()
        force = method.calc_forces(frame)
        assert len(method.last_mulliken_spin()) == 2
        assert np.isfinite(method.last_e3())
        assert frame.meta["energy"] == method.last_energy()
        np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())
        np.testing.assert_array_equal(np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"]), force)
    with pytest.raises(ValueError, match="3ob cluster"):
        se.DFTB3(se.DftbSkSet.threeob, boundary=se.DftbBoundary.lattice, multiplicity=2)
