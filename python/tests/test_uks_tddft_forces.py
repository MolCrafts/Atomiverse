"""Spin-conserving full response of two STO-3G doublets."""

import gc

import atomiverse as atv
import numpy as np
import pytest
from test_hf_bindings import scf
from test_scf import _make_frame

BOHR = 0.529177210903
HARTREE = 27.211386245988
# PySCF 2.15.1, Cartesian STO-3G, 5 alpha and 4 beta, MINAO, LDA_X,LDA_C_VWN.
# Unpruned Treutler (99,770), original Becke with Bragg radii. SCF 1e-11/1e-9,
# Casida 1e-11 from the full singles basis, UCPHF 1e-10 (Krylov lindep 1e-26).
# Coordinates in Angstrom, -tduks.Gradients.kernel(state=1,2) in Ha/bohr.
RADICALS = [
    (
        8,
        [[0.05, 0.02, 0.11], [0.03, 0.8, -0.47], [-0.06, -0.72, -0.51]],
        [
            [
                [-0.00047547748681797675, 0.0007570529837008094, -0.004701085475611322],
                [0.006644495829297492, 0.1073833814976195, 0.005423362894615202],
                [-0.006169017010902111, -0.10814043273376783, -0.0007222760983611742],
            ],
            [
                [0.03501706876881355, -0.010125696724061467, 0.3229029833238939],
                [-0.0109005075631665, 0.11619650801937453, -0.15827518342944735],
                [-0.024116559709358887, -0.10607081027918852, -0.16462779877575562],
            ],
        ],
    ),
    (
        7,
        [[0, 0, 0], [0.82, 0.08, 0.6], [-0.85, -0.05, 0.57]],
        [
            [
                [-0.005849560716264475, 0.0007913608942492975, 0.04502601665407058],
                [0.036474586618703064, 0.0022614140375185054, -0.020265642141722662],
                [-0.030625027861910015, -0.003052771951302935, -0.024760370399805165],
            ],
            [
                [0.00282571715100563, -0.007418857728089201, -0.2764746783359886],
                [0.05246016045426605, 0.007944392739387962, 0.14069857917830864],
                [-0.055285879693528495, -0.0005255319186616147, 0.13577610338684742],
            ],
        ],
    ),
]


@pytest.mark.parametrize("z, xyz, expected", RADICALS, ids=["water-cation", "amidogen"])
@pytest.mark.parametrize("response, state, style", [(scf.TDDFT, 0, "electronic"), (scf.UKSTDDFT, 1, "electron")])
def test_total_forces_preserve_frame_and_outlive_reference(z, xyz, expected, response, state, style):
    frame = _make_frame(
        [z, 1, 1], [15.999 if z == 8 else 14.007, 1.008, 1.008], np.array(xyz) / (BOHR if style == "electron" else 1.0)
    )
    frame.meta["units_style"] = style
    frame.meta["energy"] = -123.0
    frame["atoms"].insert("fx", np.full(3, 3.0))
    mf = atv.scf.UKS("STO-3G", 5, 4, "LSDA", charge=z - 7, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, 1e-9)
    mf.set_grid(99, 770)
    td = response(mf)
    values = td.calc_forces(frame, state=state)
    assert frame.meta["energy"] == -123.0
    np.testing.assert_array_equal(frame["atoms"]["fx"], 3.0)
    with pytest.raises(RuntimeError, match="converged UKS"):
        td.solve(1)
    del frame, mf, td
    gc.collect()
    assert values.shape == (3, 3) and values.dtype == np.float64
    atomic = values * (BOHR / HARTREE if style == "electronic" else 1.0)
    np.testing.assert_allclose(atomic, expected[state], atol=2e-5, rtol=0)
    np.testing.assert_allclose(atomic.sum(axis=0), 0, atol=1e-10, rtol=0)


@pytest.fixture
def water_ion():
    return _make_frame([8, 1, 1], [15.999, 1.008, 1.008], RADICALS[0][1])


def test_rejected_grid_keeps_reference(water_ion):
    mf = atv.scf.UKS("STO-3G", 5, 4, charge=1)
    mf.calc_energy(water_ion)
    with pytest.raises(ValueError, match="Lebedev"):
        mf.set_grid(99, 700)
    assert mf.grid == "Fine"
    assert atv.scf.TDDFT(mf).solve(1).energy_ev.size == 1


def test_grid_change_requires_fresh_reference(water_ion):
    mf = atv.scf.UKS("STO-3G", 5, 4, charge=1, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, 1e-9)
    mf.calc_energy(water_ion)
    tda, td = atv.scf.UKSTDA(mf), atv.scf.TDDFT(mf)
    mf.set_grid(99, 770)
    assert td.calc_forces(water_ion).shape == (3, 3)
    for response in (tda, td):
        with pytest.raises(RuntimeError, match="no SCF result"):
            response.solve(1)
    mf.calc_energy(water_ion)
    mf.set_grid(99, 770)
    for response in (tda, td):
        assert response.solve(1).energy_ev.size == 1
    mf.set_grid(99, 590)
    with pytest.raises(RuntimeError, match="no SCF result"):
        td.solve(1)
    mf.calc_energy(water_ion)
    mf.set_grid("Fine")
    with pytest.raises(RuntimeError, match="no SCF result"):
        tda.solve(1)


def test_spectra_and_retained_solution(water_ion):
    # Same PySCF input as above, TDA.kernel and TDDFT.kernel (three roots, Ha).
    mf = atv.scf.UKS("STO-3G", 5, 4, "LSDA", charge=1, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, 1e-9)
    mf.set_grid(n_radial=99, n_angular=770)
    mf.calc_energy(water_ion)
    old = mf.energy()
    td = atv.scf.TDDFT(mf)
    np.testing.assert_allclose(
        atv.scf.UKSTDA(mf).solve(3).energy_ev / HARTREE,
        [0.08202806517435751, 0.2606337906060074, 0.5175376748545324],
        rtol=0,
        atol=1e-8,
    )
    result = td.solve(3)
    np.testing.assert_allclose(
        result.energy_ev / HARTREE,
        [0.08016197867779656, 0.26021148431721286, 0.5158492061217403],
        rtol=0,
        atol=1e-8,
    )
    # PySCF 2.15.1 CasidaTDDFT.oscillator_strength(gauge="length"), same water ion and grid.
    np.testing.assert_allclose(
        result.oscillator_strength,
        [0.0013697774122605833, 5.108393545989842e-09, 0.0012354088627669728],
        rtol=0,
        atol=1e-9,
    )
    shifted = _make_frame([8, 1, 1], [15.999, 1.008, 1.008], np.array(RADICALS[0][1]) + np.array([0.37, -0.21, 0.53]))
    f = td.calc_forces(shifted)
    np.testing.assert_allclose(f, td.calc_forces(water_ion), rtol=0, atol=1e-9)
    assert mf.energy() == old


@pytest.mark.parametrize("state", [-1, 22, 2**31 - 1])
def test_invalid_state(water_ion, state):
    mf = atv.scf.UKS("STO-3G", 5, 4, charge=1)
    with pytest.raises(ValueError, match="state"):
        atv.scf.TDDFT(mf).calc_forces(water_ion, state)


def test_unsupported_reference(water_ion):
    for mf in [atv.scf.RKS("STO-3G", "LSDA"), atv.scf.UKS("STO-3G", 5, 4, "PBE", charge=1)]:
        with pytest.raises(ValueError, match="UKS"):
            atv.scf.TDDFT(mf).calc_forces(water_ion)


def test_unconverged_reference(water_ion):
    mf = atv.scf.UKS("STO-3G", 5, 4, charge=1, max_iter=1)
    with pytest.raises(RuntimeError, match="SCF did not converge"):
        atv.scf.TDDFT(mf).calc_forces(water_ion)
