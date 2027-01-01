"""Live DFTB3 evaluators for dynamics, relaxation, Monte Carlo and vibrations."""

import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
from _dftb3 import _check_snapshot, _threeob
from _dftb3 import mobile_water as mobile_water
from _dftb3 import water as water


@needs("ATV_BUILD_MD")
def test_verlet_continues_after_split_and_failed_setup(mobile_water):
    split = mobile_water.copy()
    method = _threeob()
    driver = atv.md.MD(units="metal")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(1e-4))  # ps
    driver.set_evaluator(method)
    method.set_max_iter(1)
    with pytest.raises(RuntimeError, match="SCC"):
        driver.run(split, 0)
    method.set_max_iter(200)
    for _ in range(2):
        driver.run(split, 2)
        _check_snapshot(split)
        assert method.last_scc_residual() <= method.tol

    full = atv.md.MD(units="metal")
    full.set_integrator(atv.md.integrator.VelocityVerlet(1e-4))
    full.set_evaluator(_threeob())
    full.run(mobile_water, 4)
    for key in ("x", "y", "z", "vx", "vy", "vz"):
        np.testing.assert_allclose(mobile_water["atoms"][key], split["atoms"][key], atol=1e-6, rtol=0)


@needs("ATV_BUILD_MINIMIZER")
def test_relaxation_exports_the_last_geometry(mobile_water):
    method = _threeob()
    method.calc_energy(mobile_water)
    initial = mobile_water.meta["energy"]
    driver = atv.minimizer.Minimize(units="metal")
    driver.set_optimizer(atv.minimizer.LBFGS(alpha0=0.01))
    driver.set_evaluator(method)
    assert driver.run(mobile_water, 1).iterations == 1
    assert mobile_water.meta["energy"] < initial
    _check_snapshot(mobile_water)


@needs("ATV_BUILD_MC")
def test_rejected_translation_restores_electronic_state(mobile_water):
    method = _threeob()
    driver = atv.montecarlo.MC(1.0, seed=42, units="metal")
    driver.set_mover(atv.montecarlo.TranslateMove(0.4))
    driver.set_evaluator(method)
    before = mobile_water.copy()
    _threeob().calc_energy(before)
    driver.run(mobile_water, 1)
    assert driver.attempts() == 1 and driver.accepts() == 0
    for axis in "xyz":
        np.testing.assert_array_equal(mobile_water["atoms"][axis], before["atoms"][axis])
    assert driver.current_energy() == pytest.approx(before.meta["energy"], abs=1e-5, rel=0)
    assert method.last_energy() == pytest.approx(driver.current_energy(), abs=1e-5, rel=0)
    np.testing.assert_allclose(method.last_charges(), before["atoms"]["charge"], rtol=0, atol=1e-5)
    np.testing.assert_allclose(mobile_water["atoms"]["charge"], before["atoms"]["charge"], rtol=0, atol=1e-5)


@needs("ATV_BUILD_VIB")
def test_hessian_uses_borrowed_method(mobile_water):
    method = _threeob()
    driver = atv.vibration.Hessian()
    driver.set_evaluator(method)
    result = driver.run(mobile_water)
    assert result.hessian.shape == (9, 9)
    assert len(result.frequencies) == 3
    assert 0 < method.last_scc_iterations() <= method.max_iter
