"""DFTB2 k mesh validation and periodic result layout."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv


@pytest.fixture
def hydrogen():
    frame = molpy.Frame(
        {
            "atoms": {
                "atomic_number": np.ones(2, dtype=np.uint32),
                "x": np.array([0.0, 0.8]),
                "y": np.zeros(2),
                "z": np.zeros(2),
            }
        }
    )
    frame.box = molpy.Box.cube(12.0)
    frame.meta["units_style"] = "electronic"
    return frame


def _cluster(**identity):
    return atv.semiempirical.DFTB2(
        atv.semiempirical.DftbSkSet.mio, boundary=atv.semiempirical.DftbBoundary.cluster, **identity
    )


def test_invalid_subdivision():
    method = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio)
    with pytest.raises(ValueError, match="k mesh axis"):
        method.set_k_points(atv.semiempirical.MonkhorstPack((3, 0, 1)))


def test_periodic_results(hydrogen):
    method = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio)
    method.set_k_points(atv.semiempirical.MonkhorstPack((3, 1, 1), time_reversal=False))
    assert method.calc_forces(hydrogen).shape == (2, 3)
    stress = method.calc_stress(hydrogen)
    assert len(stress) == 6
    np.testing.assert_array_equal(stress, method.last_stress())


def test_gamma_tensor_shear(hydrogen):
    hydrogen["atoms"]["y"][1] = -0.4
    hydrogen["atoms"]["z"][1] = 0.2
    method = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio)
    stress = method.calc_stress(hydrogen)
    assert abs(stress[0]) > 1e-6
    # The isolated bond virial is proportional to (1, -1/2, 1/4) outer itself.
    np.testing.assert_allclose(
        stress,
        stress[0] * np.array([1, 0.25, 0.0625, -0.5, 0.25, -0.125]),
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_array_equal(stress, method.last_stress())


def test_thermal_restrictions_and_failed_solve(hydrogen):
    with pytest.raises(ValueError, match="closed-shell cluster"):
        atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio, electronic_temperature=30000)
    d = _cluster(electronic_temperature=30000)
    with pytest.raises(AttributeError):
        d.electronic_temperature = 0
    with pytest.raises(ValueError, match="zero electronic temperature"):
        d.td_casida(hydrogen, 1)
    d.calc_energy(hydrogen)
    assert d.last_internal_energy() > d.last_energy()
    assert d.last_entropy() > 0
    assert d.last_electron_count() == pytest.approx(2)
    assert all(0 < n < 2 for n in d.last_occupations())
    with pytest.raises(ValueError, match="shell-resolved spin"):
        d.set_spin(shell_resolved=True)
    d.set_max_iter(1)
    hydrogen["atoms"]["atomic_number"] = np.array([6, 8], dtype=np.uint32)
    with pytest.raises(RuntimeError, match="SCC did not converge"):
        d.calc_energy(hydrogen)
    assert len(d.last_occupations()) == len(d.last_charges()) == 0
    assert d.last_entropy() == 0
    assert np.isnan([d.last_energy(), d.last_internal_energy()]).all()


@pytest.mark.parametrize("charge", [-2, 2])
def test_saturated_fermi_spectrum(hydrogen, charge):
    d = _cluster(charge=charge, electronic_temperature=5000)
    assert np.isfinite(d.calc_forces(hydrogen)).all()
    assert d.last_occupations().tolist() == [1 - charge / 2] * 2
    assert d.last_entropy() == 0
    assert d.last_internal_energy() == d.last_energy()


def test_thermal_electronic_energy_excludes_d3(hydrogen):
    d = _cluster(electronic_temperature=3000)
    d.calc_energy(hydrogen)
    electronic = d.last_internal_energy() - d.last_e_rep()
    d.set_dispersion(atv.semiempirical.DftbD3())
    d.calc_energy(hydrogen)
    assert d.last_e_disp() != 0
    assert d.last_internal_energy() - d.last_e_rep() - d.last_e_disp() == pytest.approx(electronic, abs=1e-12)


def test_d3_options():
    d = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio)
    assert d.dispersion is None
    d3 = atv.semiempirical.DftbD3()
    assert not d3.three_body and not d3.periodic
    assert (d3.s6, d3.s8, d3.a1, d3.a2) == (1, 0.5883, 0.5719, 3.6017)
    d.set_dispersion(atv.semiempirical.DftbD3(three_body=True, cutoff=20.0, s6=0, s8=1, a1=2, a2=3))
    d3 = d.dispersion
    assert d3.three_body
    assert (d3.cutoff, d3.s6, d3.s8, d3.a1, d3.a2) == (20, 0, 1, 2, 3)
    with pytest.raises(ValueError, match="D3 cutoff"):
        d.set_dispersion(atv.semiempirical.DftbD3(cutoff=0))
    d.set_dispersion(None)
    assert d.dispersion is None
