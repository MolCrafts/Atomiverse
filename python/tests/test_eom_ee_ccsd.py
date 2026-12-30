"""Public restricted EOM-EE-CCSD singlet roots and writeback."""

import gc

import atomiverse as atv
import molpy
import numpy as np
import pytest
from test_hf_bindings import diatomic_frame, h2_frame, water_frame


def formaldehyde():
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(30.0)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([6, 8, 1, 1], dtype=np.uint32))
    atoms.insert("mass", np.array([12.011, 15.999, 1.008, 1.008]))
    atoms.insert("x", np.zeros(4))
    atoms.insert("y", np.array([0.0, 0.0, 0.943, -0.943]))
    atoms.insert("z", np.array([0.0, 1.21, -0.587, -0.587]))
    frame["atoms"] = atoms
    return frame


# PySCF 2.15.1, these neutral geometries in Å times 1.8897261245650618,
# Cartesian STO-3G, exact RHF (energy 1e-11, gradient 1e-9), CCSD(frozen=0)
# (energy 1e-11, norm 1e-10), EOMEESinglet.kernel(nroots=3), residual <= 1e-9.
# e_corr, e_tot and the sorted excitation energies, all in Hartree.
@pytest.mark.parametrize(
    "geometry,corr,total,omega",
    [
        (
            water_frame,
            -0.0494385630302707,
            -75.01246170149314,
            [0.45667394220959157, 0.5413839516218112, 0.5984888948688001],
        ),
        (
            formaldehyde,
            -0.14251583894025321,
            -112.49650620846283,
            [0.150852833107872, 0.36862368511785076, 0.4721188683275944],
        ),
    ],
)
def test_eom_ee_ccsd(geometry, corr, total, omega):
    frame = geometry()
    mf = atv.scf.RHF("STO-3G", tol=1e-11, max_iter=200)
    mf.set_convergence(1e-11, residual=1e-9)
    cc = atv.scf.CCSD(mf)
    del mf
    gc.collect()
    result = cc.eom_ee_ccsd(frame, n_states=3)
    assert isinstance(result, atv.scf.EOMEECCSDResult)
    assert cc.converged() and result.converged and result.ccsd_iterations > 0
    assert len(result.residual_norm_ha) == 3
    assert all(0 <= r <= 1e-9 for r in result.residual_norm_ha)
    np.testing.assert_allclose(np.asarray(result.energy_ev) / 27.211386245988, omega, atol=1e-7, rtol=0)
    assert result.e_corr_ha == pytest.approx(corr, abs=1e-8, rel=0)
    assert result.e_ccsd_ha == pytest.approx(total, abs=1e-8, rel=0)
    assert frame.meta["energy"] == pytest.approx(result.e_ccsd_ha * 27.211386245988, abs=1e-9, rel=0)
    for field in ("energy_ev", "residual_norm_ha", "e_corr_ha", "e_ccsd_ha", "ccsd_iterations", "converged"):
        with pytest.raises(AttributeError):
            setattr(result, field, getattr(result, field))

    frame.meta["units_style"] = "real"
    first = cc.eom_ee_ccsd(frame)
    assert len(first.energy_ev) == len(first.residual_norm_ha) == 1
    assert first.energy_ev[0] / 27.211386245988 == pytest.approx(omega[0], abs=1e-7, rel=0)
    assert first.residual_norm_ha[0] <= 1e-9
    assert frame.meta["energy"] == pytest.approx(first.e_ccsd_ha * 27.211386245988 * 23.060547830619, abs=1e-8, rel=0)


def test_eom_ee_ccsd_preserves_lowest_doublet():
    # PySCF 2.15.1, N2 along z at 1.0977 Å, same basis and thresholds as above.
    # Lowest eigenvalues (Ha) of the full EOMEESinglet.matvec matrix.
    omega = [0.35104910615582946, 0.3510491061558505, 0.4471387405020677, 0.4654544364095252]
    frame = diatomic_frame(1.0977, element=7, mass=14.007)
    mf = atv.scf.RHF("STO-3G", tol=1e-11, max_iter=200)
    mf.set_convergence(1e-11, residual=1e-9)
    cc = atv.scf.CCSD(mf)
    cc.set_convergence(1e-10)
    for count in (2, 3, 4):
        result = cc.eom_ee_ccsd(frame, n_states=count)
        assert result.converged
        assert len(result.energy_ev) == len(result.residual_norm_ha) == count
        assert all(0 <= r <= 1e-9 for r in result.residual_norm_ha)
        np.testing.assert_allclose(np.asarray(result.energy_ev) / 27.211386245988, omega[:count], atol=1e-7, rtol=0)


def test_eom_ee_ccsd_rejects_invalid_space():
    frame = h2_frame()
    mf = atv.scf.RHF("STO-3G")
    cc = atv.scf.CCSD(mf)
    # H2 has one spatial single and one double.
    for count in (-1, 0, 3):
        with pytest.raises(ValueError, match=r"count|Too many"):
            cc.eom_ee_ccsd(frame, count)
    cc.set_frozen(1)
    with pytest.raises(ValueError, match="frozen"):
        cc.eom_ee_ccsd(frame)
    cc.set_frozen(0)
    mf.set_density_fitting("JK")
    with pytest.raises(ValueError, match="exact integrals"):
        cc.eom_ee_ccsd(frame)
    assert frame.meta["energy"] == -314.15


@pytest.mark.parametrize("channel", ["ee", "ip", "ea"])
def test_eom_ccsd_rejects_zero_pno_threshold(channel):
    frame = water_frame()
    frame.meta["energy"] = 42.0
    cc = atv.scf.CCSD(atv.scf.RHF("STO-3G"))
    cc.set_pno_threshold(0.0)
    with pytest.raises(ValueError, match="PNO-CCSD supports ground-state energies only"):
        getattr(cc, f"eom_{channel}_ccsd")(frame)
    assert frame.meta["energy"] == 42.0


def test_eom_ee_ccsd_rejects_no_virtuals():
    frame = diatomic_frame(2.5, element=2, mass=4.0026)
    with pytest.raises(ValueError, match="virtual"):
        atv.scf.CCSD(atv.scf.RHF("STO-3G")).eom_ee_ccsd(frame)
    assert frame.meta["energy"] == -314.15


@pytest.mark.parametrize("stage", ["SCF reference", "amplitudes"])
def test_eom_ee_ccsd_rejects_failed_reference(stage):
    frame = water_frame()
    frame.meta["energy"] = 42.0
    cc = atv.scf.CCSD(atv.scf.RHF("STO-3G", max_iter=1 if stage == "SCF reference" else 200))
    cc.set_max_iter(1)
    with pytest.raises(ValueError, match=f"{stage} did not converge"):
        cc.eom_ee_ccsd(frame)
    assert frame.meta["energy"] == 42.0
