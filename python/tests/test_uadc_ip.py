"""Signed electron removal from real UHF determinants."""

import atomiverse as atv
import numpy as np
import pytest
from test_hf_bindings import scf
from test_scf import _make_frame

# PySCF 2.15.1, cartesian STO-3G, doublets, MINAO, 1e-11 energy
# and gradient tolerances. Coordinates below in Å times 1.8897261245650618.
# All-electron ADC(3) IP, compute_properties=False, approx_trans_moments=True.
# Diagonalize UADCIP.gen_matvec images of unit vectors separately by spin.
# Each row gives UHF e_tot (Ha), dimension, then five roots per spin
# (Ha times 27.211386245988). Spin denotes the removed electron.
_PINS = [
    (
        0,
        -74.36263751866605,
        (55, 36),
        [9.511470361945388, 12.124788678754749, 12.46116191862544, 13.575869876477501, 13.721466562087304],
        [8.958550901170387, 13.295762193512166, 13.683673747920219, 25.499924082476525, 28.453981820188478],
    ),
    (
        1,
        -74.65592438960357,
        (85, 62),
        [26.799300750274096, 28.150857183469025, 30.027803694055216, 31.40431894553061, 32.996199369923524],
        [26.190881657311213, 31.23454531345099, 32.87666161600929, 46.61706864320859, 48.62503087313292],
    ),
]


def _reference(charge, max_iter=300):
    xyz = [(0, 0, 0), (0, -0.757, 0.587), (0, 0.757, 0.587)] if charge else [(0, 0, 0), (0, 0, 0.9697)]
    frame = _make_frame([8, 1, 1][: len(xyz)], [16.0, 1.0, 1.0][: len(xyz)], xyz)
    mf = atv.scf.UHF("STO-3G", 5, 4, charge=charge, tol=1e-11, max_iter=max_iter)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, 1e-11)
    mf.calc_energy(frame)
    return mf, frame


@pytest.mark.parametrize("charge,total,dimensions,alpha,beta", _PINS)
def test_ip_adc3_energy_and_spin(charge, total, dimensions, alpha, beta):
    mf, frame = _reference(charge)
    assert mf.converged()
    assert mf.energy() == pytest.approx(total, abs=1e-8, rel=0)
    assert (mf.n_alpha, mf.n_beta) == (5, 4)
    before = frame.meta["energy"]
    solver = atv.scf.UADC(mf)
    del mf
    lowest = solver.ip_adc3(n_states=5)
    assert isinstance(lowest, scf.UIPADC3Result)
    pins = sorted([(e, "alpha") for e in alpha] + [(e, "beta") for e in beta])
    np.testing.assert_allclose(lowest.energy_ev, [e for e, _ in pins[:5]], atol=1e-5, rtol=0)
    assert list(lowest.removed_spin) == [s for _, s in pins[:5]]
    assert max(lowest.residual_norm_ha) <= 1e-9
    assert solver.ip_adc3().energy_ev[0] == pytest.approx(pins[0][0], abs=1e-5, rel=0)
    roots = solver.ip_adc3(sum(dimensions))
    for spin, values, size in zip(("alpha", "beta"), (alpha, beta), dimensions, strict=True):
        sector = roots.energy_ev[np.array(roots.removed_spin) == spin]
        assert sector.size == size
        np.testing.assert_allclose(sector[:5], values, atol=1e-5, rtol=0)
    assert max(roots.residual_norm_ha) <= 1e-9
    assert frame.meta["energy"] == before


def test_ip_adc3_snapshot():
    result = atv.scf.UADC(_reference(0)[0]).ip_adc3()
    for name in ("energy_ev", "residual_norm_ha", "removed_spin"):
        values = getattr(result, name)
        original = values.copy()
        values[0] = "alpha" if name == "removed_spin" else 100.0
        np.testing.assert_array_equal(getattr(result, name), original)
        with pytest.raises(AttributeError):
            setattr(result, name, values)


def test_ip_adc3_reference_and_count():
    with pytest.raises(TypeError):
        atv.scf.UADC(atv.scf.RHF("STO-3G"))
    with pytest.raises(RuntimeError, match="converge UHF"):
        atv.scf.UADC(_reference(1, max_iter=1)[0]).ip_adc3()
    mf, _ = _reference(0)
    solver = atv.scf.UADC(mf)
    for count in (-1, 0, 92):
        with pytest.raises(ValueError, match="n_states"):
            solver.ip_adc3(count)
    mf.set_damping(0.2)
    with pytest.raises(RuntimeError, match="calc_energy"):
        solver.ip_adc3()
