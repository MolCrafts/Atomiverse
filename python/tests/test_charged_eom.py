"""Restricted CCSD charged-state public calls."""

import gc

import pytest
from test_hf_bindings import h2_frame, scf


@pytest.mark.parametrize("channel", ["ip", "ea"])
def test_charged_roots(channel):
    frame = h2_frame()
    cc = scf.CCSD(scf.RHF("STO-3G"))
    cc.set_diis(0)
    cc.set_max_iter(300)
    gc.collect()
    run = getattr(cc, f"eom_{channel}_ccsd")
    first = run(frame)
    assert isinstance(first, getattr(scf, f"EOM{channel.upper()}CCSDResult"))
    assert len(first.energy_ev) == 1
    assert first.converged and cc.converged() and first.ccsd_iterations > 0
    assert frame.meta["energy"] == pytest.approx(first.e_ccsd_ha * 27.211386245988)
    for name in (
        "energy_ev",
        "residual_norm_ha",
        "e_ccsd_ha",
        "e_corr_ha",
        "ccsd_iterations",
        "converged",
    ):
        with pytest.raises(AttributeError):
            setattr(first, name, getattr(first, name))

    frame.meta["units_style"] = "real"
    both = run(frame, n_states=2)
    assert len(both.energy_ev) == len(both.residual_norm_ha) == 2
    assert both.energy_ev[0] == pytest.approx(first.energy_ev[0])
    assert both.energy_ev[1] > both.energy_ev[0]
    assert max(both.residual_norm_ha) <= 1e-9
    assert both.e_ccsd_ha == pytest.approx(first.e_ccsd_ha)
    assert frame.meta["energy"] == pytest.approx(first.e_ccsd_ha * 627.50947)


@pytest.mark.parametrize("channel", ["ip", "ea"])
def test_charged_failure_preserves_frame(channel):
    frame = h2_frame()
    rhf = scf.RHF("STO-3G")
    cc = scf.CCSD(rhf)
    cc.set_max_iter(1)
    run = getattr(cc, f"eom_{channel}_ccsd")
    for count in (-1, 0, 3):
        with pytest.raises(ValueError, match=r"counts|Too many"):
            run(frame, count)
    with pytest.raises(ValueError, match="amplitudes did not converge"):
        run(frame)
    rhf.set_density_fitting("JK")
    with pytest.raises(ValueError, match="exact integrals"):
        run(frame)
    assert frame.meta["energy"] == -314.15
