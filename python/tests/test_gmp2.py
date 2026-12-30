"""Real canonical spinor MP2 energies in Hartree."""

import gc

import atomiverse as atv
import pytest
from _domains import skip_module_unless
from test_scf import _make_frame

skip_module_unless("ATV_BUILD_HF")

LINE = [(0.0, 0.0, 0.0), (0.74, 0.0, 0.0), (2.8, 0.0, 0.0)]


def test_calc_energy_refreshes_reference_and_converts_frame_total():
    mf = atv.scf.GHF("STO-3G", 3, spin_rotation=0.0)
    method = atv.scf.GMP2(mf)
    frame = _make_frame([1] * 3, [1.008] * 3, LINE)
    frame.meta["units_style"] = "real"
    original = method.calc_energy(frame)
    assert isinstance(original, atv.scf.MP2Result)
    assert mf.converged()
    assert original.e_tot == pytest.approx(-1.5948299110034552, abs=1e-8, rel=0)
    assert original.e_corr_os == original.e_corr_ss == original.e_corr_singles == 0.0
    assert not original.ri and original.frozen == 0
    assert frame.meta["energy"] == pytest.approx(original.e_tot * 27.211386245988 * 23.060547830619, abs=1e-8, rel=0)
    moved = _make_frame([1] * 3, [1.008] * 3, [*LINE[:2], (2.6, 0.0, 0.0)])
    changed = method.calc_energy(moved)
    assert abs(changed.e_corr - original.e_corr) > 1e-7
    assert changed.e_tot == pytest.approx(mf.energy() + changed.e_corr, abs=1e-12, rel=0)
    assert moved.meta["energy"] == pytest.approx(changed.e_tot * 27.211386245988, abs=1e-11, rel=0)
    del mf
    gc.collect()
    assert method.calc_energy(frame).e_tot == pytest.approx(original.e_tot, abs=1e-10, rel=0)


def test_gmp2_controls():
    method = atv.scf.GMP2(atv.scf.GHF("STO-3G", 3))
    with pytest.raises(ValueError, match="all electrons"):
        method.set_frozen(1)
    doc = method.set_spin_scaling.__doc__
    assert "(1, 1)" in doc and "SCS" in doc and "SOS" in doc and "unsupported" in doc
    method.set_spin_scaling(1.0, 1.0)
    with pytest.raises(ValueError, match="spin scaling"):
        method.set_spin_scaling(1.0, 0.0)
    assert method.frozen == 0 and method.os_scale == method.ss_scale == 1.0
