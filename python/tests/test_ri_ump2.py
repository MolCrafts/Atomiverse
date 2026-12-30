"""All-electron fitted UHF and canonical doubles energies in Hartree."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_HF")


def _diatomic(z, distance):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([8, z], dtype=np.uint32))
    atoms.insert("mass", np.array([15.999, 1.008 if z == 1 else 15.999]))
    atoms.insert("x", np.zeros(2))
    atoms.insert("y", np.zeros(2))
    atoms.insert("z", np.array([0.0, distance]))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(20.0)
    return frame


# PySCF 2.15.1, neutral OH doublet / O2 triplet, z in Å times
# 1.8897261245650618 Bohr/Å. Spherical def2-SVP, UHF.density_fit with
# def2-universal-jkfit (only_dfj for J), MINAO, no damping or level shift,
# DIIS(12) from cycle 5, 200 cycles, conv_tol=1e-12, conv_tol_grad=1e-10.
# DFUMP2(mf, frozen=0).kernel(with_t2=False) reuses mf.with_df. Columns
# are mf.e_tot, mp.e_corr_os, mp.e_corr_ss, mp.e_corr, mp.e_tot in Ha.
@pytest.mark.parametrize(
    "method,z,distance,counts,mode,expected",
    [
        (
            atv.scf.UMP2,
            1,
            0.97,
            (5, 4),
            "JK",
            [-75.32505182517936, -0.11388646141503732, -0.03674408207146125, -0.15063054348649857, -75.47568236866586],
        ),
        (
            atv.scf.MP2,
            8,
            1.2075,
            (9, 7),
            "JK",
            [-149.4902042241052, -0.24080449544401933, -0.10716584963803122, -0.34797034508205055, -149.83817456918726],
        ),
        (
            atv.scf.MP2,
            1,
            0.97,
            (5, 4),
            "J",
            [-75.32512246848303, -0.11389873578758808, -0.036748653642984457, -0.15064738943057254, -75.4757698579136],
        ),
    ],
)
def test_calc_energy_matches_fitted_spin_channels(method, z, distance, counts, mode, expected):
    frame = _diatomic(z, distance)
    uhf = atv.scf.UHF("def2-SVP", *counts, tol=1e-12, max_iter=200)
    uhf.set_threads(1)
    uhf.set_init_guess("minao")
    uhf.set_damping(0.0)
    uhf.set_level_shift(0.0)
    uhf.set_convergence(uhf.tol, residual=1e-10)
    uhf.set_diis(12, start=5)
    uhf.set_density_fitting(mode, aux_basis="def2-universal-jkfit")
    result = method(uhf).calc_energy(frame)
    assert uhf.converged() and (uhf.n_alpha, uhf.n_beta) == counts
    assert result.ri and result.frozen == 0
    values = [uhf.energy(), result.e_corr_os, result.e_corr_ss, result.e_corr, result.e_tot]
    np.testing.assert_allclose(values, expected, atol=1e-8, rtol=0)
    assert frame.meta["energy"] == pytest.approx(result.e_tot * 27.211386245988, rel=0, abs=1e-9)


def test_set_density_fitting_rejects_invalid_choices():
    uhf = atv.scf.UHF("def2-SVP", 5, 4)
    assert uhf.density_fitting == "none"
    uhf.set_density_fitting("JK")
    with pytest.raises(ValueError, match="mode must"):
        uhf.set_density_fitting("K")
    with pytest.raises(ValueError, match="aux_basis"):
        uhf.set_density_fitting("J", aux_basis="def2-SVP")
    assert uhf.density_fitting == "JK"
    assert uhf.aux_basis == "def2-universal-jkfit"


def test_calc_energy_refreshes_fit_after_geometry_and_mode_changes():
    uhf = atv.scf.UHF("def2-SVP", 5, 4, max_iter=200)
    uhf.set_init_guess("minao")
    uhf.set_convergence(1e-12, 1e-10)
    uhf.set_diis(12, 5)
    uhf.set_damping(0.0)
    uhf.set_level_shift(0.0)
    mp = atv.scf.MP2(uhf)
    uhf.set_density_fitting("JK")
    first = mp.calc_energy(_diatomic(1, 0.97))
    assert first.ri
    moved = mp.calc_energy(_diatomic(1, 1.02))
    assert moved.ri and abs(moved.e_tot - first.e_tot) > 1e-6
    uhf.set_density_fitting("none")
    assert not mp.calc_energy(_diatomic(1, 1.02)).ri
    uhf.set_density_fitting("JK")
    assert mp.calc_energy(_diatomic(1, 0.97)).e_tot == pytest.approx(first.e_tot, rel=0, abs=1e-9)
    mp.set_frozen(1)
    with pytest.raises(ValueError, match="frozen-core"):
        mp.calc_energy(_diatomic(1, 0.97))
