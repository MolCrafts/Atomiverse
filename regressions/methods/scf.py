"""Hartree-Fock, Kohn-Sham and correlated methods: systems, calls and rows."""

from __future__ import annotations

from dataclasses import replace

import atomiverse as atv
import numpy as np
from model import (
    _HF,
    _ISOLATED,
    _PAIRS,
    _SQM,
    FORCE,
    FORCE_SYMMETRY,
    HARTREE,
    SIZE,
    STRESS,
    SYMMETRY,
    Method,
    classical,
    differenced,
    energy_only,
    evaluator,
    rhf_sto3g,
)
from systems import (
    System,
    displaced_water_chain,
    hydrogen,
    water,
    water_pair,
)


def rhf_x2c():
    method = atv.scf.RHF("6-31G", max_iter=200, x2c=True)
    method.set_convergence(1e-11, 1e-8)
    return method


def _cvs_ip_adc2x(frame):
    rhf = atv.scf.RHF("STO-3G", tol=1e-12)
    rhf.set_convergence(rhf.tol, residual=1e-12)
    rhf.calc_energy(frame)
    return atv.scf.ADC(rhf).cvs_ip_adc2x(1).energy_ev[0]


def _uhf_x2c():
    method = atv.scf.UHF("6-31G*", 5, 4, charge=1, max_iter=200, x2c=True)
    method.set_init_guess("minao")
    method.set_damping(0.0)
    method.set_diis(8, 1)
    method.set_convergence(1e-11, residual=1e-8)
    return method


def _dhf(frame):
    method = atv.scf.DHF("6-31G", tol=1e-11, residual=1e-8, nuclear_exponents={1: 2e9}, with_ssss=False)
    return method.calc_energy(frame).energy_ha * HARTREE


def _dhf_gaunt(frame):
    method = atv.scf.DHF("STO-3G", tol=1e-11, residual=1e-8, max_iter=200, with_ssss=False)
    method.set_gaunt(True)
    return method.calc_energy(frame).energy_ha * HARTREE


def _ri_jk(cation: bool):
    method = atv.scf.UHF("def2-SVP", 5, 4, charge=1) if cation else atv.scf.RHF("def2-SVP")
    method.set_init_guess("minao")
    method.set_density_fitting("JK")
    method.set_convergence(1e-11, residual=1e-8)
    return method


def _embedded_water_ion() -> System:
    return replace(
        water_pair(),
        columns={
            "qm": np.array([1, 1, 1, 0, 0, 0], dtype=np.uint64),
            "charge": [0.0, 0.0, 0.0, -0.834, 0.417, 0.417],
        },
    )


def _embedded_ion(engine):
    engine.set_init_guess("minao")
    engine.set_convergence(1e-11, 1e-8)
    term = atv.scf.QmmmElectrostatic([], 5.0, 5.0)
    term.set_evaluator(engine)
    return term


def _rhf_symmetry(frame, want):
    method = atv.scf.RHF("6-31G", tol=1e-11, max_iter=200)
    method.set_convergence(1e-11, residual=1e-8)
    method.set_symmetry("C2v", {"A1": 8, "B1": 0})
    result = method.calc_energy(frame)
    assert result.converged
    if FORCE in want:
        method.calc_forces(frame)
    assert method.converged()
    assert method.irrep_populations == {"A1": 8, "B1": 0, "B2": 2}


def _dmet_dimer():
    return replace(hydrogen(), columns={"group_mask": np.array([1, 2], dtype=np.uint64)}, topology={"bonds": [[0, 1]]})


def _hubbard_dmet(frame):
    return atv.scf.HubbardDMET(t=1.0, u=4.0).calc_energy(frame).e_tot * HARTREE


def _dmet(frame):
    return atv.scf.DMET(atv.scf.RHF("STO-3G", tol=1e-12)).calc_energy(frame).e_tot * HARTREE


def _ghf_cfmm(frame, want):
    method = atv.scf.GHF("6-31G", len(frame["atoms"]["atomic_number"]), spin_rotation=np.pi / 3)
    method.set_coulomb("cfmm")
    method.set_diis(8, start=0)
    method.set_damping(0.0)
    method.set_convergence(1e-11, residual=1e-8)
    method.calc_energy(frame)
    assert method.converged()
    energy = frame.meta["energy"]
    if FORCE in want:
        method.calc_forces(frame)
        assert method.converged()
        assert abs(frame.meta["energy"] - energy) < 1e-8


def _rhf_cdiis(frame, want):
    method = atv.scf.RHF("STO-3G", tol=1e-12, max_iter=200)
    method.set_init_guess("minao")
    method.set_diis(8, start=1)
    method.set_damping(0.0)
    method.set_level_shift(0.0)
    method.set_convergence(method.tol, residual=1e-10)
    if FORCE in want:
        method.calc_forces(frame)
    else:
        method.calc_energy(frame)
    assert method.converged() and 0 <= method.diis_error < method.residual_tol


def _rhf_guess(frame, want, guess):
    method = atv.scf.RHF("6-31G", max_iter=200)
    method.set_init_guess(guess)
    method.set_diis(8, start=1)
    method.set_damping(0.0)
    method.set_convergence(1e-11, residual=1e-8)
    if FORCE in want:
        method.calc_forces(frame)
    else:
        method.calc_energy(frame)
    assert method.converged()


def _ccsd_density(frame):
    method = atv.scf.CCSD(atv.scf.RHF("STO-3G", tol=1e-12))
    return method.calc_density(frame).e_tot * HARTREE


def _ccsd_t_gradient(frame, want):
    reference = atv.scf.RHF("STO-3G", tol=1e-12, max_iter=200)
    reference.set_convergence(1e-12, residual=1e-10)
    method = atv.scf.CCSD(reference)
    method.set_convergence(1e-11)
    if FORCE in want:
        method.calc_forces(frame, triples=True)
    else:
        method.ccsd_t(frame)


def _counterpoise(frame):
    method = atv.scf.RHF("STO-3G", tol=1e-11, max_iter=200)
    method.set_convergence(method.tol, residual=1e-8)
    method.set_diis(8, 1)
    return atv.scf.Counterpoise().run(frame, method, charges=(1, -1)).e_int_cp * HARTREE


def _methylene():
    return System(np.array([6, 1, 1]), np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.4], [-1.0, 0.0, 0.4]]))


def _spin_flip(frame, solver, count, populations=(5, 3), memory_mb=None):
    mf = atv.scf.UHF("STO-3G", *populations, max_iter=200)
    if memory_mb is not None:
        mf.set_max_memory_mb(memory_mb)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, residual=1e-10)
    mf.calc_energy(frame)
    # Follow the same isolated root. Only TDA counts the multiplet partner.
    return solver(mf).solve(count).energy_ev[-1]


def _rohf_stability(frame):
    """Minimum internal curvature as a scalar in eV for the symmetry checks."""
    mf = atv.scf.ROHF("STO-3G", 9, 7)
    mf.set_init_guess("minao")
    mf.set_diis(12, start=1)
    mf.set_damping(0.0)
    mf.set_convergence(1e-13, residual=1e-11)
    mf.calc_energy(frame)
    return atv.scf.Stability(mf).run().internal_eigenvalue * HARTREE


def _uhf_stability(frame):
    """Internal curvature [eV]. Its differences test scalar symmetry and give no molecular forces."""
    mf = atv.scf.UHF("STO-3G", 5, 4, charge=1, max_iter=200)
    mf.set_convergence(1e-13, 1e-11)
    mf.calc_energy(frame)
    return atv.scf.UHFStability(mf).run().internal_eigenvalue * HARTREE


def _mp2(frame):
    return atv.scf.MP2(atv.scf.RHF("6-31G*", tol=1e-12)).calc_energy(frame).e_tot * HARTREE


def _m06_2x():
    method = atv.scf.RKS("6-31G*", "M06-2X", tol=1e-11)
    # The high-order kinetic density fit needs dense angular quadrature
    # to resolve the torque under a general rotation.
    method.set_grid(100, 770)
    method.set_convergence(1e-11, residual=1e-8)
    return method


def _ip_adc2_density(frame):
    mf = atv.scf.RHF("STO-3G", max_iter=200)
    mf.set_convergence(1e-11, 1e-10)
    mf.calc_energy(frame)
    state = atv.scf.ADC(mf).ip_adc2_density()
    dm = state.density_mo[0]
    np.testing.assert_allclose(dm, dm.T, atol=1e-10, rtol=0)
    np.testing.assert_allclose(dm.trace(), 9, atol=1e-10, rtol=0)
    return state.spectrum.energy_ev[0]


def _gmp2(frame):
    mf = atv.scf.GHF("STO-3G", 3, max_iter=2500, spin_rotation=2 * np.pi / 3)
    mf.set_damping(0.0)
    # A longer history follows rounding near the solution: some orientations then stall or end in a higher state.
    mf.set_diis(4, start=0)
    mf.set_convergence(1e-12, residual=1e-10)
    result = atv.scf.MP2(mf).calc_energy(frame)
    z = mf.spin_density_block("alpha", "alpha") - mf.spin_density_block("beta", "beta")
    moments = np.stack([2 * mf.spin_density_block().diagonal(), z.diagonal()])
    assert np.linalg.svd(moments, compute_uv=False)[1] > 1e-3
    return result.e_tot * HARTREE


def _mp4(frame):
    return atv.scf.MP4(atv.scf.RHF("STO-3G", tol=1e-12)).calc_energy(frame).e_tot * HARTREE


def _eom_ee_ccsd(frame):
    # Converge the orbitals tightly before differencing excited-state totals.
    rhf = atv.scf.RHF("STO-3G", tol=1e-12, max_iter=200)
    rhf.set_convergence(1e-12, residual=1e-10)
    cc = atv.scf.CCSD(rhf)
    cc.set_convergence(1e-12)
    result = cc.eom_ee_ccsd(frame)
    return result.e_ccsd_ha * HARTREE + result.energy_ev[0]


def _vertical_cpcm(frame):
    reference = atv.scf.CPCM("STO-3G")
    target = atv.scf.CPCM("6-31G")
    for method in (reference, target):
        method.set_convergence(1e-10, residual=1e-8)
    assert reference.calc_energy(frame).converged
    target.set_nonequilibrium(reference, 1.78)
    assert target.calc_energy(frame).converged
    return target.energy() * HARTREE


def _f12_pairs(frame):
    """Occupied trace of the bare Yukawa and kinetic terms at zeta = 1/Bohr."""
    rhf = atv.scf.RHF("def2-SVP", tol=1e-12, max_iter=200)
    rhf.set_convergence(1e-12, residual=1e-10)
    rhf.calc_energy(frame)
    y = atv.scf.F12Pairs(rhf, 1.0).run().yukawa
    r = atv.scf.F12Pairs(rhf, 2.0).run().slater
    v = -(5 * np.einsum("iijj", y) - np.einsum("ijji", y)) / 4
    b = (7 * np.einsum("iijj", r) + np.einsum("ijji", r)) / 32
    return (v + b) * HARTREE


def _ueom_ea_ccsd(frame):
    """Lowest signed vertical attachment to the water cation."""
    mf = atv.scf.UHF("STO-3G", 5, 4, charge=1, tol=1e-12, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_convergence(mf.tol, residual=1e-10)
    return atv.scf.UCCSD(mf).eom_ea_ccsd(frame).energy_ev[0]


def ump2():
    """All-electron doublet water cation for energy and curvature."""
    ref = atv.scf.UHF("STO-3G", 5, 4, charge=1, tol=1e-12, max_iter=200)
    ref.set_init_guess("minao")
    ref.set_convergence(1e-12, residual=1e-11)
    ref.set_diis(3, start=1)
    ref.set_damping(0)
    return atv.scf.MP2(ref)


def _ri_ump2(frame):
    uhf = atv.scf.UHF("def2-SVP", 5, 4, charge=1, max_iter=200)
    uhf.set_init_guess("minao")
    uhf.set_convergence(1e-12, 1e-10)
    uhf.set_density_fitting("JK")
    return atv.scf.UMP2(uhf).calc_energy(frame).e_tot * HARTREE


def _td_amplitudes(frame):
    # The finite differences amplify orbital errors in the excitation energy.
    reference = atv.scf.RHF("STO-3G", tol=1e-12, max_iter=200)
    reference.set_convergence(reference.tol, residual=1e-12)
    reference.calc_energy(frame)
    assert reference.converged()
    roots = atv.scf.TDHF(reference).solve(1)
    metric = sum(np.sum(x**2 - y**2) for x, y in zip(roots.x, roots.y, strict=True))
    np.testing.assert_allclose(metric, 1, rtol=0, atol=1e-9)
    return reference.energy() * HARTREE + roots.energy_ev[0]


def _qd_nevpt2(frame):
    rhf = atv.scf.RHF("6-31G", tol=1e-12)
    return atv.scf.QDNEVPT2(rhf, 2, 2, [0.5, 0.0, 0.5]).calc_energy(frame).energies[0] * HARTREE


def _gf2_gap(frame):
    rhf = atv.scf.RHF("STO-3G", tol=1e-11)
    rhf.set_convergence(1e-11, residual=1e-9)
    rhf.calc_energy(frame)
    return atv.scf.GF2(rhf).solve().gap_ev


def _contour_gap(frame):
    rhf = atv.scf.RHF("STO-3G", max_iter=200)
    rhf.set_convergence(1e-11, 1e-9)
    rhf.calc_energy(frame)
    assert rhf.converged()
    homo, lumo = atv.scf.G0W0(rhf).solve_cd([4, 5])
    return (lumo - homo) * HARTREE


def _ea_adc3(frame):
    mf = atv.scf.RHF("STO-3G", max_iter=200)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, 1e-9)
    mf.calc_energy(frame)
    return atv.scf.ADC(mf).ea_adc3().energy_ev[0]


def _uadc3(frame):
    mf = atv.scf.UHF("STO-3G", 5, 4, charge=1, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, 1e-10)
    mf.calc_energy(frame)
    return atv.scf.UADC3(mf).solve(1).energy_ev[0]


def _xc_provider(a, b, aa, ab, bb):
    """Slater exchange plus a bounded function of the total density gradient."""
    va = -np.cbrt((6 / np.pi) * a)
    vb = -np.cbrt((6 / np.pi) * b)
    sigma = aa + 2 * ab + bb
    f = 0.75 * (a * va + b * vb) + 0.002 * sigma / (1 + sigma)
    derivative = 0.002 / (1 + sigma) ** 2
    return f, va, vb, derivative, 2 * derivative, derivative


def _pbe0_exchange():
    method = atv.scf.RKS("STO-3G", "PBE0", max_iter=200)
    method.set_grid("Fine")
    method.set_convergence(1e-11, residual=1e-8)
    method.set_exact_exchange(0.40)
    return method


def _ks_d4(charge):
    if charge:
        method = atv.scf.UKS("STO-3G", 5, 4, "PBE", charge=charge, max_iter=200)
    else:
        method = atv.scf.RKS("STO-3G", "PBE", max_iter=200)
    method.set_grid("Fine")
    method.set_convergence(1e-11, residual=1e-9)
    d4 = atv.scf.D4()
    d4.set_charge(charge)
    d4.set_three_body(1)
    method.set_dispersion(d4)
    return method


def _provider_ks(open_shell):
    xc = atv.scf.XcFunctional(_xc_provider, ingredients="rho_sigma")
    if open_shell:
        return atv.scf.UKS("STO-3G", 5, 4, xc, charge=1, tol=1e-11)
    return atv.scf.RKS("STO-3G", xc, tol=1e-11)


def _mp2_density(frame):
    result = atv.scf.MP2(atv.scf.RHF("STO-3G", tol=1e-12)).calc_density(frame, order=2)
    one, pair = result.rdm1, result.rdm2
    assert np.isfinite(one).all() and np.isfinite(pair).all()
    np.testing.assert_allclose(one, one.T, atol=1e-12, rtol=0)
    np.testing.assert_allclose(pair, pair.transpose(2, 3, 0, 1), atol=1e-12, rtol=0)
    np.testing.assert_allclose(pair, pair.transpose(1, 0, 3, 2), atol=1e-12, rtol=0)
    return frame.meta["energy"]


def _linearized_gap(frame):
    rhf = atv.scf.RHF("STO-3G", max_iter=200)
    rhf.set_convergence(1e-11, 1e-9)
    rhf.calc_energy(frame)
    assert rhf.converged()
    spectrum = atv.scf.G0W0(rhf, linearized=True).run()
    assert spectrum.converged
    return spectrum.gap_ev


def _oxygen():
    return System(np.array([8, 8]), np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.2075]]))


def uks_lsda():
    ks = atv.scf.UKS("STO-3G", 9, 7, "LSDA", max_iter=200)
    ks.set_init_guess("minao")
    ks.set_convergence(1e-11, 1e-9)
    return ks


def _df_uccsd(frame):
    mf = atv.scf.UHF("def2-SVP", 9, 7, tol=1e-12, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_convergence(mf.tol, residual=1e-9)
    mf.set_damping(0.0)
    mf.set_diis(8, 1)
    mf.set_density_fitting("JK")
    cc = atv.scf.UCCSD(mf)
    cc.set_max_iter(200)
    return cc.calc_energy(frame).e_tot * HARTREE


def _casci_gradient(frame, want):
    ref = atv.scf.RHF("STO-3G", max_iter=200)
    ref.set_convergence(1e-12, 1e-10)
    method = atv.scf.CASCI(ref)
    if FORCE in want:
        method.calc_forces(frame, 2, 2)
    else:
        # calc_energy leaves the RHF total in the Frame.
        frame.meta["energy"] = method.calc_energy(frame, 2, 2).e_casci * HARTREE


def _open_casscf(frame):
    ref = atv.scf.ROHF("STO-3G", 9, 7)
    ref.set_init_guess("minao")
    ref.set_convergence(1e-12, 1e-8)
    method = atv.scf.CASSCF(ref, 6, 8)
    method.set_max_iter(200)
    return method.calc_energy(frame).e_casscf * HARTREE


def _romp2(frame):
    mf = atv.scf.ROHF("6-31G", 9, 7, tol=1e-12, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_damping(0.0)
    mf.set_diis(12, start=1)
    mf.set_convergence(mf.tol, residual=1e-10)
    method = atv.scf.ROMP2(mf)
    method.set_semicanonical(True)
    return method.calc_energy(frame).e_tot * HARTREE


def _romp2_gradient():
    mf = atv.scf.ROHF("6-31G", 5, 4, charge=1, tol=1e-12, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_damping(0.0)
    mf.set_diis(12, start=1)
    mf.set_convergence(mf.tol, residual=1e-10)
    return atv.scf.ROMP2(mf)


def _wb97m_triplet(frame, want):
    """Neutral triplet methylene avoids the 1/R repulsion of two water cations."""
    copies = int(np.count_nonzero(frame["atoms"]["atomic_number"] == 6))
    method = atv.scf.UKS("6-31G*", 5 * copies, 3 * copies, "WB97M", tol=1e-11)
    method.set_init_guess("minao")
    if FORCE in want:
        method.calc_forces(frame)
    else:
        method.calc_energy(frame)
    assert method.converged()


def _wb97x():
    # Resolve the angular variation of the B97 gradient enhancements for the torque check.
    method = atv.scf.RKS("6-31G*", "WB97X", tol=1e-11)
    method.set_grid(99, 1454)
    return method


def _local_cc(frame):
    rhf = atv.scf.RHF("STO-3G")
    rhf.set_convergence(1e-12, 1e-10)
    method = atv.scf.CCSD(rhf)
    # Stable ranks across the finite-difference stencil (173 of 220 retained).
    method.set_pno_threshold(1e-10)
    return method.calc_energy(frame).e_tot * HARTREE


def _casci_root(frame):
    return (
        atv.scf.CASCI(atv.scf.RHF("STO-3G", tol=1e-12)).calc_energy(frame, 2, 2, n_states=2).root_energies[1] * HARTREE
    )


def _df_casci(frame):
    rhf = atv.scf.RHF("STO-3G", tol=1e-12)
    rhf.set_density_fitting("JK")
    return atv.scf.CASCI(rhf).calc_energy(frame, 4, 4).e_casci * HARTREE


def _fci_root(frame):
    return atv.scf.FCI(atv.scf.RHF("STO-3G", tol=1e-12)).calc_energy(frame, n_states=2).root_energies[1] * HARTREE


def _rks_ts(frame, want):
    frame.box = None
    ks = atv.scf.RKS("STO-3G", "PBE", tol=1e-11, max_iter=150)
    ks.set_convergence(1e-11, residual=1e-10)
    ts = atv.scf.TkatchenkoScheffler(ks, 0.94, 20.0)
    if FORCE in want:
        ts.calc_forces(frame)
    else:
        ts.calc_energy(frame)


def _vv10(frame):
    method = atv.scf.RKS("STO-3G", "WB97M", tol=1e-12)
    method.set_grid("SG1")
    method.set_vv10(True)
    method.calc_energy(frame)
    return method.energy() * HARTREE


def _uadc3_ip(frame):
    """Lowest signed ionization energy of the water cation in eV."""
    mf = atv.scf.UHF("STO-3G", 5, 4, charge=1, tol=1e-11, max_iter=300)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, 1e-11)
    mf.calc_energy(frame)
    return atv.scf.UADC(mf).ip_adc3().energy_ev[0]


def _uadc_cvs_ip(frame):
    """Lowest core ionization of the water cation in eV."""
    mf = atv.scf.UHF("STO-3G", 5, 4, charge=1, tol=1e-11, max_iter=300)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, 1e-10)
    mf.calc_energy(frame)
    return atv.scf.UADC(mf).cvs_ip_adc2(1).energy_ev[0]


def _ueom_ip_ccsd(frame):
    """First vertical ionization of the water cation in eV."""
    mf = atv.scf.UHF("STO-3G", 5, 4, charge=1, tol=1e-11, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, residual=1e-8)
    return atv.scf.UCCSD(mf).eom_ip_ccsd(frame).energy_ev[0]


def _bse(frame):
    """Recover the first bright transition energy [eV] from the length-gauge strength."""
    mf = atv.scf.RHF("STO-3G", tol=1e-11, max_iter=200)
    mf.set_convergence(1e-11, 1e-9)
    mf.calc_energy(frame)
    result = atv.scf.BSE(mf).solve()
    mu = result.transition_dipole_au[0]
    norm2 = mu @ mu
    assert norm2 > 1e-12
    energy = 1.5 * result.oscillator_strength[0] * HARTREE / norm2
    assert abs(energy - result.energy_ev[0]) <= 1e-12
    return energy


def _ubse(frame):
    """First spin-conserving excited total energy of the water cation in eV."""
    mf = atv.scf.UHF("STO-3G", 5, 4, charge=1, tol=1e-11, max_iter=300)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, 1e-11)
    mf.calc_energy(frame)
    return mf.energy() * HARTREE + atv.scf.UBSE(mf).solve(1).energy_ev[0]


def _cis(state: int):
    """The energy and the forces of an excited singlet."""

    def solve(frame, want):
        reference = atv.scf.RHF("6-31G", tol=1e-12)
        reference.calc_energy(frame)
        excited = atv.scf.TDA(reference)
        energy = frame.meta["energy"] + excited.solve(state + 1).energy_ev[state]
        if FORCE in want:
            for k, column in zip("xyz", excited.calc_forces(frame, state=state).T, strict=True):
                frame["atoms"].insert("f" + k, column.copy())
        frame.meta["energy"] = energy

    return solve


def _uks_beta_imom(frame):
    """Vertical beta gap of the water cation in eV."""
    method = atv.scf.UKS("STO-3G", 5, 4, "LSDA", charge=1, max_iter=200)
    method.set_convergence(1e-11, 1e-8)
    method.set_init_guess("minao")
    method.set_damping(0.0)
    method.set_diis(8)
    method.set_grid(99, 1454)
    return method.delta_scf(frame, 3, 4, spin="beta").delta_e_ev


def _water_cation_response(frame):
    """Spin-conserving LSDA response of the water cation."""
    reference = atv.scf.UKS("STO-3G", 5, 4, "LSDA", charge=1, max_iter=200)
    reference.set_convergence(1e-11, 1e-9)
    reference.set_init_guess("minao")
    reference.set_grid(99, 770)
    reference.calc_energy(frame)
    assert reference.converged()
    return atv.scf.TDDFT(reference)


def _uks_tddft(frame, want):
    """Lowest spin-conserving excitation of the water cation."""
    excited = _water_cation_response(frame)
    frame.meta["energy"] += excited.solve(1).energy_ev[0]
    if FORCE in want:
        for k, column in zip("xyz", excited.calc_forces(frame).T, strict=True):
            frame["atoms"].insert("f" + k, column.copy())


def _mbd(frame):
    frame.box = None
    return atv.scf.MBD().calc_energy(frame) * HARTREE


def _mbd_forces(frame, _want):
    frame.box = None
    atv.scf.MBD(rhf_sto3g()).calc_forces(frame)


def _mol_ts(frame, _want):
    # Even the displaced energy reads use the joint energy and force solve.
    frame.box = None
    atv.scf.TkatchenkoScheffler(rhf_sto3g(), 0.94, 20).calc_forces(frame)


def _xdm(frame):
    reference = atv.scf.RKS("STO-3G", "PBE", tol=1e-12)
    reference.calc_energy(frame)
    return atv.scf.XDM("STO-3G", 0.754, 1.102).calc_energy(frame, reference) * HARTREE


def _xdm_fixed_forces(frame, want):
    reference = atv.scf.RKS("STO-3G", "PBE", tol=1e-12)
    reference.calc_energy(frame)
    model = atv.scf.XDM(reference, 0.754, 1.102)
    frame.meta["energy"] = model.calc_energy(frame) * HARTREE
    if FORCE in want:
        for axis, column in zip("xyz", model.fixed_forces.T, strict=True):
            frame["atoms"].insert("f" + axis, column * HARTREE * 1.8897261245650618)


def _d4(frame, want):
    method = atv.scf.D4()
    if FORCE in want:
        for k, column in zip("xyz", method.calc_forces(frame).T, strict=True):  # [Ha/Bohr]
            frame["atoms"].insert("f" + k, column * HARTREE / 0.529177210903)
    frame.meta["energy"] = method.calc_energy(frame) * HARTREE


def _periodic_dimer():
    """An off-axis dimer with nonzero forces in both singlet and triplet states."""
    return System(np.ones(2, dtype=int), np.array([[0.12, 0.17, 0.19], [0.32, 0.29, 0.91]]), np.eye(3) * 2.2)


def _krhf():
    method = atv.scf.KRHF("STO-3G", tol=1e-11)
    method.set_k_points(atv.scf.MonkhorstPack((2, 1, 1), time_reversal=False))
    return method


def _periodic_stress(unrestricted):
    method = atv.scf.KUHF("STO-3G", 4, 0, tol=1e-11) if unrestricted else _krhf()
    if unrestricted:
        method.set_k_points(atv.scf.MonkhorstPack((2, 1, 1), time_reversal=False))
    method.set_fft_mesh((19, 21, 23))
    return method


def spherical_hf(ion):
    reference = atv.scf.UHF("def2-SVP", 5, 4, charge=1, max_iter=200) if ion else atv.scf.RHF("def2-SVP", max_iter=200)
    reference.set_convergence(1e-11, 1e-8)
    reference.set_init_guess("minao")
    return reference


def _embedded_hydrogen():
    return System(
        np.array([1, 1, 8, 8]),
        np.array([[0.3, 5, 5], [9.55, 5.12, 4.95], [8.25, 6.65, 5.31], [1.51, 3.4, 4.71]]),
        cell=10 * np.eye(3),
        units="metal",
        types=np.ones(4, np.uint64),
        columns={"charge": [0.0, 0.0, 0.31, -0.23], "qm": np.array([1, 1, 0, 0], np.uint64)},
    )


def _wrapped_oniom():
    return System(
        np.array([1, 8, 6, 18, 18]),
        np.array(
            [[0.69, 0.76, 0.46], [15.85, 0.40, 0.12], [13.10, 3.43, 17.65], [1.65, -1.55, 1.8], [-2.3, -0.6, 0.8]]
        ),
        cell=np.array([[16.0, 3.0, -2.0], [0.0, 17.0, 2.0], [0.0, 0.0, 18.0]]),
        units="metal",
        types=np.array([1, 2, 3, 4, 4]),
        columns={"charge": [0.24, -0.41, 0.19, -0.15, 0.09], "qm": np.array([1, 1, 0, 0, 0], np.uint64)},
        topology={"bonds": np.array([[1, 2]])},
    )


def _periodic_oniom():
    coeff = atv.potentials.pair.LJTypeCoeff
    lj = [coeff(1, 1, 0.006, 0.68), coeff(2, 2, 0.011, 0.92), coeff(3, 3, 0.009, 1.12), coeff(4, 4, 0.014, 1.45)]
    rhf = atv.scf.RHF("STO-3G", tol=1e-11)
    rhf.set_convergence(1e-11, residual=1e-8)
    return atv.semiempirical.QmmmOniom(lj, 5.5, with_coulomb=True).set_evaluator(rhf)


def _electrostatic():
    term = atv.scf.QmmmElectrostatic([], 4.0, 4.0)
    term.set_evaluator(atv.scf.RHF("STO-3G", tol=1e-11))
    return term


def _polarizable_cluster():
    return System(
        np.array([1, 2, 8, 8, 8]),
        np.array([[0, 0, 0], [1.1, -0.3, 0.4], [2.4, 1.1, -0.4], [0.25, 2.2, 0.8], [-0.6, -0.75, 2.2]]),
        units="metal",
        types=np.ones(5, np.uint64),
        columns={"charge": [0.0, 0.0, 0.23, -0.31, 0.12], "qm": np.array([1, 1, 0, 0, 0], np.uint64)},
    )


def _polarizable():
    term = atv.scf.QmmmPolarizable([], 6.0, 6.0)
    term.set_evaluator(atv.scf.NuclearSiteEvaluator())
    term.set_polarization(0.85)
    term.set_convergence(1e-12)
    return term


def _capped_water():
    return System(
        np.array([8, 1, 6, 6]),
        np.array([[0.0, 0.0, 0.0], [0.91, 0.23, -0.14], [-0.42, 1.36, 0.37], [2.54, -1.26, 1.13]]),
        cell=20 * np.eye(3),
        units="metal",
        types=np.ones(4, np.uint64),
        columns={"charge": [-0.38, 0.21, 0.29, -0.17], "qm": np.array([1, 1, 0, 0], np.uint64)},
        topology={"bonds": [[0, 2]]},
    )


def _mechanical_rks():
    term = atv.scf.QmmmMechanical([atv.potentials.pair.LJTypeCoeff(1, 1, 0.0017, 1.24)], 5.0)
    term.set_link_scale(0.65)
    ks = atv.scf.RKS("STO-3G", "PBE", tol=1e-11, max_iter=100)
    ks.set_init_guess("minao")
    ks.set_convergence(1e-11, residual=1e-8)
    ks.set_grid("Fine")
    term.set_evaluator(ks)
    return term


# fmt: off
METHODS = [
    # molecular orbitals and densities
    Method("ghf-direct-spinor", water, energy_only(lambda frame: atv.scf.ComplexGHF("STO-3G", tol=1e-11, residual=1e-8).calc_energy(frame).energy_ha * HARTREE), frozenset({SYMMETRY}), (_HF,)),
    Method("dhf-forces", lambda: System(
        np.array([9, 1, 9, 1]),
        np.array([[0., 0., 0.], [.31, -.42, .79], [2.96, .32, -.12], [3.2, .98, .52]])),
        evaluator(lambda: atv.scf.DHF("STO-3G", tol=1e-11, residual=1e-8, max_iter=200)), frozenset({FORCE, SYMMETRY}), (_HF,)),
    Method("dhf", hydrogen, energy_only(_dhf), frozenset({SYMMETRY, SIZE}), (_HF,)),
    Method("dhf-point", water, energy_only(lambda frame: atv.scf.DHF("6-31G", tol=1e-11, residual=1e-8, max_iter=200).calc_energy(frame).energy_ha * HARTREE), frozenset({SYMMETRY, SIZE}), (_HF,)),
    Method("dhf-gaunt", water, energy_only(_dhf_gaunt), frozenset({SYMMETRY}), (_HF,)),
    Method("periodic-oniom", _wrapped_oniom, classical(5.5, _periodic_oniom), frozenset({FORCE, SYMMETRY}), (_HF, _SQM, *_PAIRS)),
    Method("ghf-cfmm", hydrogen, _ghf_cfmm, frozenset({SIZE}), (_HF,)),
    Method("qmmm-electrostatic", _embedded_hydrogen, classical(4.0, _electrostatic), frozenset({FORCE, SYMMETRY}), (_HF, *_PAIRS)),
    Method("qmmm-polarizable", _polarizable_cluster, classical(6.0, _polarizable), frozenset({FORCE, SYMMETRY}), (_HF, _SQM, *_PAIRS)),
    Method("qmmm-mechanical-rks", _capped_water, classical(5.0, _mechanical_rks), frozenset({FORCE, SYMMETRY}), (_HF, _SQM, *_PAIRS, "ATV_BUILD_EVALUATE")),
    Method("hf-3c", water, energy_only(lambda frame: atv.scf.HF3c(tol=1e-12).calc_energy(frame).e_tot * HARTREE), frozenset({SYMMETRY, SIZE}), (_HF,)),
    Method("rhf", water, evaluator(lambda: atv.scf.RHF("6-31G*", tol=1e-11)), _ISOLATED, (_HF,)),
    Method("rhf-symmetry", lambda: System(
        np.array([8, 1, 1]), np.array([[0., 0., .1173], [0., .7572, -.4692], [0., -.7572, -.4692]])
    ), _rhf_symmetry, frozenset({SYMMETRY}), (_HF,)),
    Method("rhf-svp", water, evaluator(lambda: spherical_hf(False)), _ISOLATED, (_HF,)),
    Method("uhf-svp", water, evaluator(lambda: spherical_hf(True)), _ISOLATED - {SIZE}, (_HF,)),
    Method("rhf-ri-jk", water, evaluator(lambda: _ri_jk(False)), frozenset({FORCE, SYMMETRY}), (_HF,)),
    Method("rhf-x2c", water, evaluator(rhf_x2c), frozenset({FORCE, SYMMETRY}), (_HF,)),
    Method("uhf-x2c", water, evaluator(_uhf_x2c), frozenset({FORCE, SYMMETRY}), (_HF,)),
    Method("uhf-ri-jk", water, evaluator(lambda: _ri_jk(True)), frozenset({FORCE, SYMMETRY}), (_HF,)),
    Method("rhf-minao", water, evaluator(lambda: atv.scf.RHF("def2-SVP", tol=1e-11)), _ISOLATED, (_HF,)),
    # Two HCl molecules allow the symmetry check to exchange equal nuclei.
    Method("rhf-sto3g-hcl", lambda: System(
        np.array([17, 1]), np.array([[0.0, 0.0, 0.0], [0.27, -0.19, 1.26]])
    ).doubled([4.0, 1.0, 0.0]), evaluator(rhf_sto3g), _ISOLATED, (_HF,)),
    Method("almo-eda", lambda: System(
        np.ones(4, dtype=int),
        np.array([[0., 0., 0.], [.74, 0., 0.], [.25, .31, 2.11], [.25, 1.05, 2.11]]),
        columns={"group_mask": np.array([1, 1, 2, 2], dtype=np.uint64)},
    ), energy_only(lambda f: atv.scf.EDA("STO-3G").calc_energy(f).polarization * HARTREE), frozenset({SYMMETRY}), (_HF,)),
    # Exchange of the two oxygens must carry the hydronium and hydroxide labels with them.
    Method("counterpoise", lambda: System(
        np.array([8, 1, 1] * 2),
        np.array([[0., 0., .1173], [0., .7572, -.4692], [0., -.7572, -.4692],
                  [4., 0., .1173], [.95, 0., .3673], [4., -.7572, -.4692]]),
        columns={"group_mask": np.array([1, 1, 1, 2, 1, 2], dtype=np.uint64)},
    ), energy_only(_counterpoise), frozenset({SYMMETRY}), (_HF,)),
    Method("rhf-cdiis", displaced_water_chain, _rhf_cdiis, frozenset({FORCE}), (_HF,)),
    Method("rhf-huckel", water, lambda frame, want: _rhf_guess(frame, want, "huckel"), frozenset({FORCE}), (_HF,)),
    Method("rhf-sap", water, lambda frame, want: _rhf_guess(frame, want, "sap"), frozenset({FORCE}), (_HF,)),
    Method("wb97x", water, evaluator(_wb97x), _ISOLATED, (_HF,), grid=3e-4),
    Method("rohf-stability", _oxygen, energy_only(_rohf_stability), frozenset({SYMMETRY}), (_HF,)),
    Method("uhf-stability", water, energy_only(_uhf_stability), frozenset({SYMMETRY}), (_HF,)),
    Method("rks", water, evaluator(lambda: atv.scf.RKS("6-31G*", "PBE", tol=1e-11)), _ISOLATED, (_HF,), grid=3e-4),
    Method("m06-2x", water, evaluator(_m06_2x), _ISOLATED, (_HF,), grid=3e-4),
    Method("cvs-ip-adc2x", water, energy_only(_cvs_ip_adc2x), frozenset({SYMMETRY}), (_HF,)),
    Method("gks", water, energy_only(lambda frame: atv.scf.GKS("STO-3G").calc_energy(frame).energy_ha * HARTREE), frozenset({SYMMETRY, SIZE}), (_HF,), grid=3e-4),
    Method("gks-multicollinear-pbe", water, energy_only(lambda frame: atv.scf.GKS("STO-3G", xc="PBE", spin_samples=6).calc_energy(frame).energy_ha * HARTREE), frozenset({SYMMETRY, SIZE}), (_HF,), grid=3e-4),
    Method("rks-def2-mtzvp", water, evaluator(lambda: atv.scf.RKS("def2-mTZVP", "PBE", tol=1e-11)), _ISOLATED, (_HF,), grid=3e-4),
    Method("rks-exchange", water, evaluator(_pbe0_exchange), _ISOLATED, (_HF,), grid=3e-4),
    Method("ccsd-density", water, energy_only(_ccsd_density), frozenset({SYMMETRY, SIZE}), (_HF,)),
    Method("ccsd-t-gradient", water, _ccsd_t_gradient, frozenset({FORCE, SYMMETRY}), (_HF,)),
    Method("krhf", _periodic_dimer, evaluator(_krhf), frozenset({FORCE, SYMMETRY}), (_HF,)),
    Method("krhf-stress", _periodic_dimer, evaluator(lambda: _periodic_stress(False)), frozenset({STRESS}), (_HF,), strain="any"),
    Method("kuhf", _periodic_dimer, evaluator(lambda: atv.scf.KUHF("STO-3G", 2, 0, tol=1e-11)), frozenset({FORCE, SYMMETRY}), (_HF,)),
    Method("kuhf-stress", _periodic_dimer, evaluator(lambda: _periodic_stress(True)), frozenset({STRESS}), (_HF,), strain="any"),
    Method("rks-ts", water, _rks_ts, frozenset({FORCE, SYMMETRY}), (_HF,), grid=3e-4),
    Method("dmet", _dmet_dimer, energy_only(_dmet), frozenset({SYMMETRY}), (_HF,)),
    Method("hubbard-dmet", _dmet_dimer, energy_only(_hubbard_dmet), frozenset({SYMMETRY, SIZE}), (_HF,)),
    Method("rks-def2-msvp", water, evaluator(lambda: atv.scf.RKS("def2-mSVP", "PBE", tol=1e-11)), _ISOLATED, (_HF,), grid=3e-4),
    Method("uhf-qmmm", _embedded_water_ion, classical(5.0, lambda: _embedded_ion(atv.scf.UHF("6-31G", 5, 4, charge=1))), frozenset({FORCE}), (_HF, *_PAIRS)),
    Method("uks-qmmm", _embedded_water_ion, classical(5.0, lambda: _embedded_ion(atv.scf.UKS("6-31G", 5, 4, xc="PBE", charge=1))), frozenset({FORCE}), (_HF, *_PAIRS)),
    Method("rks-d4", water, evaluator(lambda: _ks_d4(0)), _ISOLATED - {SIZE}, (_HF,), grid=3e-4),
    Method("rks-provider", water, evaluator(lambda: _provider_ks(False)), _ISOLATED, (_HF,), grid=3e-4),
    Method("uks-lsda-hessian", _oxygen, evaluator(uks_lsda), frozenset({FORCE}), (_HF,)),
    Method("uks-d4", water, evaluator(lambda: _ks_d4(1)), _ISOLATED - {SIZE}, (_HF,), grid=3e-4),
    Method("uks-provider", water, evaluator(lambda: _provider_ks(True)), _ISOLATED - {SIZE}, (_HF,), grid=3e-4),
    Method("casci-roots", water, energy_only(_casci_root), frozenset({SYMMETRY}), (_HF,)),
    Method("df-casci", water, energy_only(_df_casci), frozenset({SYMMETRY}), (_HF,)),
    Method("fci-roots", hydrogen, energy_only(_fci_root), frozenset({SYMMETRY}), (_HF,)),
    Method("mp2", water, energy_only(_mp2), frozenset({SYMMETRY, SIZE}), (_HF,)),
    Method("ip-adc2-density", water, energy_only(_ip_adc2_density), frozenset({SYMMETRY}), (_HF,)),
    Method("gmp2", lambda: System(np.array([1, 1, 1]), np.array([[0., 0., 0.], [1., 0., 0.], [0.5, np.sqrt(3) / 2, 0.]])), energy_only(_gmp2), frozenset({SYMMETRY}), (_HF,)),
    Method("mp4", water, energy_only(_mp4), frozenset({SYMMETRY, SIZE}), (_HF,)),
    # Halving the displacement twice reduces the excited-state force truncation error by two orders.
    Method("eom-ee-ccsd", water, differenced(_eom_ee_ccsd, step=0.00125), frozenset({SYMMETRY}), (_HF,)),
    # Rotating the 302-point switched cavity shifts numerical forces by up to 0.00089 eV/Å.
    Method("vertical-cpcm", water, energy_only(_vertical_cpcm), frozenset({SYMMETRY}), (_HF,), grid=1e-3),
    Method("f12-pairs", water, energy_only(_f12_pairs), frozenset({SYMMETRY}), (_HF,)),
    Method("ump2", water, energy_only(lambda f: ump2().calc_energy(f).e_tot * HARTREE), frozenset({SYMMETRY}), (_HF,)),
    Method("ri-ump2", water, energy_only(_ri_ump2), frozenset({SYMMETRY}), (_HF,)),
    Method("td-amplitudes", water, energy_only(_td_amplitudes), frozenset({SYMMETRY}), (_HF,)),
    Method("qd-nevpt2", water, energy_only(_qd_nevpt2), frozenset({SYMMETRY}), (_HF,)),
    Method("gf2", water, energy_only(_gf2_gap), frozenset({SYMMETRY}), (_HF,)),
    Method("g0w0-cd-gap", water, energy_only(_contour_gap), frozenset({SYMMETRY}), (_HF,)),
    Method("ea-adc3", water, energy_only(_ea_adc3), frozenset({SYMMETRY}), (_HF,)),
    Method("uadc3-ee", water, energy_only(_uadc3), frozenset({SYMMETRY}), (_HF,)),
    Method("mp2-density", water, energy_only(_mp2_density), frozenset({SYMMETRY, SIZE}), (_HF,)),
    Method("g0w0-linearized-gap", water, energy_only(_linearized_gap), frozenset({SYMMETRY}), (_HF,)),
    Method("df-uccsd", _oxygen, energy_only(_df_uccsd), frozenset({SYMMETRY}), (_HF,)),
    Method("casci-gradient", water, _casci_gradient, frozenset({FORCE, SYMMETRY}), (_HF,)),
    Method("open-casscf", _oxygen, energy_only(_open_casscf), frozenset({SYMMETRY}), (_HF,)),
    Method("romp2", lambda: System(np.array([8, 8]), np.array([[0., 0., 0.], [0., 0., 1.2075]])), energy_only(_romp2), frozenset({SYMMETRY}), (_HF,)),
    Method("romp2-gradient", water, evaluator(_romp2_gradient), frozenset({FORCE}), (_HF,)),
    Method("ueom-ea-ccsd", water, energy_only(_ueom_ea_ccsd), frozenset({SYMMETRY}), (_HF,)),
    Method("sf-tda", _methylene, energy_only(lambda frame: _spin_flip(frame, atv.scf.SfTDA, 3)), frozenset({SYMMETRY}), (_HF,)),
    Method("sf-tda-direct", _oxygen, energy_only(lambda f: _spin_flip(f, atv.scf.SfTDA, 4, (9, 7), 0)), frozenset({SYMMETRY}), (_HF,)),
    Method("sf-tdhf", _methylene, energy_only(lambda frame: _spin_flip(frame, atv.scf.SfTDHF, 2)), frozenset({SYMMETRY}), (_HF,)),
    Method("sf-tdhf-direct", _oxygen, energy_only(lambda f: _spin_flip(f, atv.scf.SfTDHF, 3, (9, 7), 0)), frozenset({SYMMETRY}), (_HF,)),
    Method("local-cc", water_pair, energy_only(_local_cc), frozenset({SYMMETRY}), (_HF,)),
    Method("wb97m", water, evaluator(lambda: atv.scf.RKS("6-31G*", "WB97M", tol=1e-11)), frozenset({SYMMETRY, SIZE}), (_HF,), grid=3e-4),
    Method("wb97m-cation", water, evaluator(lambda: atv.scf.UKS("6-31G*", 5, 4, "WB97M", charge=1, tol=1e-11)), frozenset({SYMMETRY}), (_HF,), grid=3e-4),
    Method("wb97m-triplet", _methylene, _wb97m_triplet, frozenset({SIZE}), (_HF,), grid=3e-4),
    Method("wb97m-v", water, energy_only(_vv10), frozenset({SYMMETRY, SIZE}), (_HF,), grid=5e-3),
    Method("uadc3-ip", water, energy_only(_uadc3_ip), frozenset({SYMMETRY}), (_HF,)),
    Method("uadc-cvs-ip", water, energy_only(_uadc_cvs_ip), frozenset({SYMMETRY}), (_HF,)),
    Method("ueom-ip-ccsd", water, energy_only(_ueom_ip_ccsd), frozenset({SYMMETRY}), (_HF,)),
    Method("bse", water, energy_only(_bse), frozenset({SYMMETRY}), (_HF,)),
    Method("ubse", water, energy_only(_ubse), frozenset({SYMMETRY}), (_HF,)),
    Method("excited-state", water, _cis(1), frozenset({FORCE, SYMMETRY}), (_HF,)),
    Method("uks-beta-imom", water, energy_only(_uks_beta_imom), frozenset({SYMMETRY}), (_HF,)),
    Method("uks-tddft-forces", water, _uks_tddft, frozenset({FORCE, SYMMETRY}), (_HF,)),
    Method("d3", water_pair, classical(None, lambda: atv.scf.D3Zero()), _ISOLATED, (_HF,)),
    # B3LYP-D3(BJ) gives a measurable force on this water pair.
    Method("d3bj-atm", water_pair, classical(32., lambda: atv.scf.D3BJ(s8=1.9889, a1=.3981, a2=4.4211, s9=1)), _ISOLATED, (_HF, "ATV_BUILD_NEIGHBOR")),
    Method("d3zero-atm", water_pair, classical(32., lambda: atv.scf.D3Zero(s9=1)), _ISOLATED, (_HF, "ATV_BUILD_NEIGHBOR")),
    # A closer dimer gives a measurable force even with short-range BJ damping.
    Method("d3bj", lambda: replace(water().doubled([2.8, 0.0, 0.5]), units="metal"), classical(None, lambda: atv.scf.D3BJ()), _ISOLATED, (_HF,)),
    Method("d4", water_pair, _d4, _ISOLATED, (_HF,)),
    Method("mbd", lambda: replace(water(), columns={"hirshfeld_ratio": np.array([0.28, 0.39, 0.34])}), energy_only(_mbd), frozenset({SYMMETRY, SIZE}), (_HF,)),
    Method("mbd-forces", water, _mbd_forces, frozenset({FORCE}), (_HF,)),
    Method("hf3c-gcp", water_pair, classical(32.0, lambda: atv.scf.GCP(atv.scf.GCP.Method.HF3c)), _ISOLATED, (_HF,)),
    Method("pbeh3c-gcp", water_pair, classical(32.0, lambda: atv.scf.GCP(atv.scf.GCP.Method.PBEh3c)), _ISOLATED, (_HF,)),
    Method("mol-ts", water, _mol_ts, frozenset({FORCE}), (_HF,)),
    Method("xdm", water, energy_only(_xdm), frozenset({SIZE}), (_HF,)),
    Method("xdm-fixed-forces", water, _xdm_fixed_forces, frozenset({FORCE_SYMMETRY}), (_HF,)),
]
# fmt: on
