"""Python binding contract for restricted third-order electron attachment."""

import gc

import atomiverse as atv
import numpy as np
import pytest
from test_hf_bindings import h2_frame


def test_ea_adc3_keeps_reference_alive():
    frame = h2_frame(0.8)
    frame["atoms"]["atomic_number"] = np.array([2, 1], dtype=np.uint32)
    frame["atoms"]["mass"] = np.array([4.0026, 1.008])
    mf = atv.scf.RHF("STO-3G", charge=1, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, 1e-9)
    solver = atv.scf.ADC(mf)
    mf.calc_energy(frame)
    energy = frame.meta["energy"]
    coords = np.array(frame["atoms"]["z"], copy=True)
    del mf
    gc.collect()
    result = solver.ea_adc3(n_states=2)
    assert isinstance(result, atv.scf.EAADC3Result)
    # The first HeH+ root pinned in EaAdc3Test, returned in eV.
    assert result.energy_ev[0] == pytest.approx(-5.01051444421725, abs=1e-5)
    assert result.spec_factor[0] == pytest.approx(1.9879377227430381, abs=1e-6)
    assert all(0 <= r <= 1e-9 for r in result.residual_norm_ha)
    assert frame.meta["energy"] == energy
    np.testing.assert_array_equal(frame["atoms"]["z"], coords)
    for name in ("energy_ev", "spec_factor", "residual_norm_ha"):
        assert len(getattr(result, name)) == 2
        with pytest.raises(AttributeError):
            setattr(result, name, [])


def test_ea_adc3_uses_latest_reference():
    mf = atv.scf.RHF("STO-3G")
    solver = atv.scf.ADC(mf)
    mf.calc_energy(h2_frame())
    first = solver.ea_adc3()
    assert len(first.energy_ev) == 1
    mf.calc_energy(h2_frame(1.1))
    assert solver.ea_adc3().energy_ev != pytest.approx(first.energy_ev)
    for count in (-1, 0, 3):
        with pytest.raises(ValueError, match="root count"):
            solver.ea_adc3(count)
    mf.set_density_fitting("JK")
    with pytest.raises((RuntimeError, ValueError)):
        solver.ea_adc3()
