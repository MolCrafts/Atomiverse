"""Public HF binding contracts; tiny frames exercise bridges, not new oracles."""

from __future__ import annotations

import gc
import math
from functools import partial
from pathlib import Path

import atomiverse as atv
import numpy as np
import pytest
from _domains import skip_module_unless

molpy = pytest.importorskip("molpy")
# atomiverse.scf raises MissingDomainError (an ImportError, not a
# ModuleNotFoundError) without the hf module; pytest >= 9 importorskip no
# longer skips on it, so the domain is checked first.
skip_module_unless("ATV_BUILD_HF")
scf = pytest.importorskip("atomiverse.scf")


def diatomic_frame(distance=0.74, *, element, mass):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("x", np.array([0.0, 0.0], dtype=np.float64))
    atoms.insert("y", np.array([0.0, 0.0], dtype=np.float64))
    atoms.insert("z", np.array([0.0, distance], dtype=np.float64))
    atoms.insert("mass", np.full(2, mass, dtype=np.float64))
    atoms.insert("atomic_number", np.full(2, element, dtype=np.uint32))
    for name, value in (("fx", 0.125), ("fy", -0.25), ("fz", 0.5)):
        atoms.insert(name, np.full(2, value, dtype=np.float64))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(20.0)
    frame.meta["energy"] = -314.15
    return frame


h2_frame = partial(diatomic_frame, element=1, mass=1.008)


def test_cpu_backend_info_reports_compiler_and_observed_team():
    info = scf.backend_info()
    assert info["backend"] == "cpu"
    assert info["compiler"] and info["compiler_id"] and info["compiler_version"]
    assert info["compiler_executable"]
    assert 1 <= info["openmp_threads"] <= info["openmp_max_threads"]
    assert info["openmp"] and info["openmp_version"] > 0


@pytest.mark.parametrize(
    "name,args",
    [
        ("RHF", {}),
        ("UHF", {"n_alpha": 1, "n_beta": 1}),
        ("ROHF", {"n_alpha": 1, "n_beta": 1}),
        ("GHF", {"n_electrons": 2}),
    ],
)
def test_cpu_hf_public_methods_and_energy_only_frame_roundtrip(name, args):
    cls = getattr(scf, name)
    method = cls(basis="STO-3G", tol=1e-10, max_iter=200, **args)
    method.set_init_guess("hcore")
    assert not hasattr(method, "integral_mode")
    assert method.max_memory_mb == 4000.0 and method.mpi is False
    method.set_max_memory_mb(4000.0)
    method.set_threads(1)
    method.set_damping(0.0)
    method.set_convergence(method.tol, residual=1e-6)
    method.set_diis(8, start=1)
    assert method.basis == "STO-3G" and method.tol == 1e-10
    assert method.max_iter == 200 and method.charge == 0
    assert method.damping == 0.0 and method.diis_history == 8
    assert method.diis_start == 1 and method.residual_tol == 1e-6
    with pytest.raises(ValueError, match="max_memory_mb"):
        method.set_max_memory_mb(-1)
    with pytest.raises(ValueError, match="init_guess"):
        method.set_init_guess("guess")
    frame = h2_frame()
    method.calc_energy(frame)
    assert method.converged() and method.iterations() > 0
    assert frame.meta["energy"] == pytest.approx(method.energy() * 27.211386245988, abs=1e-8)
    for key, value in (("fx", 0.125), ("fy", -0.25), ("fz", 0.5)):
        np.testing.assert_array_equal(np.asarray(frame["atoms"][key]), np.full(2, value))
    if name == "ROHF":
        assert method.n_alpha == method.n_beta == 1
    if name == "GHF":
        assert method.n_electrons == 2 and method.guess_spin_rotation == 0.2
        ab = np.asarray(method.spin_density_block("alpha", "beta"))
        ba = np.asarray(method.spin_density_block("beta", "alpha"))
        assert ab.shape == ba.shape == (2, 2)
        np.testing.assert_allclose(ab, ba.T, atol=1e-14)
        assert not np.shares_memory(ab, ba)
        with pytest.raises(ValueError, match="spin"):
            method.spin_density_block("up", "beta")


def test_rhf_x2c_is_opt_in_and_read_only():
    assert scf.RHF("STO-3G", 0, 1e-12, 200).x2c is False
    method = scf.RHF("STO-3G", x2c=True)
    assert method.x2c is True
    with pytest.raises(AttributeError):
        method.x2c = False


def test_rhf_x2c_force_and_energy_roundtrip():
    frame = h2_frame()
    method = scf.RHF("STO-3G", tol=1e-12, x2c=True)
    method.calc_energy(frame)
    assert method.converged() and method.iterations() > 0
    energy = method.energy()
    assert frame.meta["energy"] == pytest.approx(energy * 27.211386245988, abs=1e-8)
    forces = np.asarray(method.calc_forces(frame))
    assert method.converged() and method.energy() == pytest.approx(energy, abs=1e-10)
    assert frame.meta["energy"] == pytest.approx(energy * 27.211386245988, abs=1e-8)
    assert forces.shape == (2, 3) and forces[0, 2] > 0
    for axis, key in enumerate(("fx", "fy", "fz")):
        np.testing.assert_array_equal(frame["atoms"][key], forces[:, axis])
    ordinary = scf.RHF("STO-3G", tol=1e-12)
    ordinary.calc_energy(frame)
    assert energy < ordinary.energy() - 1e-5


@pytest.mark.parametrize("method, counts", [(scf.RHF, ()), (scf.UHF, (25, 25))])
def test_x2c_rejects_iodine_ecp_before_frame_writeback(method, counts):
    frame = diatomic_frame(2.67, element=53, mass=126.90447)
    keys = ("x", "y", "z", "atomic_number", "mass", "fx", "fy", "fz")
    before = {key: np.array(frame["atoms"][key], copy=True) for key in keys}
    with pytest.raises(RuntimeError, match=r"x2c.*I \(Z=53\)"):
        method("def2-TZVPPD", *counts, x2c=True).calc_energy(frame)
    assert frame.meta["energy"] == -314.15
    for key, values in before.items():
        np.testing.assert_array_equal(frame["atoms"][key], values)


def test_ghf_forces_publish_energy_forces_and_spin_density():
    frame = h2_frame(0.90)
    method = scf.GHF("STO-3G", n_electrons=2, spin_rotation=0.0)
    forces = np.asarray(method.calc_forces(frame))
    assert method.converged() and method.iterations() > 0
    assert np.isfinite(method.energy()) and np.isfinite(forces).all()
    assert frame.meta["energy"] == pytest.approx(method.energy() * 27.211386245988, abs=1e-8)
    columns = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
    np.testing.assert_allclose(forces, columns, atol=1e-8, rtol=0)
    ab = np.asarray(method.spin_density_block("alpha", "beta"))
    ba = np.asarray(method.spin_density_block("beta", "alpha"))
    np.testing.assert_allclose(ab, ba.T, atol=1e-14)
    np.testing.assert_allclose(ab, 0, atol=1e-14)


def test_ghf_coulomb_settings():
    method = atv.scf.GHF("6-31G", 2)
    assert (method.coulomb, method.cfmm_order, method.cfmm_threshold) == ("direct", 10, 1e-9)
    method.set_coulomb("cfmm", cfmm_order=5, cfmm_threshold=1e-7)
    for key, value in (("coulomb", "cfmm"), ("cfmm_order", 5), ("cfmm_threshold", 1e-7)):
        assert getattr(method, key) == value
        with pytest.raises(AttributeError):
            setattr(method, key, value)
    with pytest.raises(ValueError, match="direct or cfmm"):
        method.set_coulomb("ri")
    with pytest.raises(ValueError, match="cfmm_order"):
        method.set_coulomb("cfmm", cfmm_order=-1)
    for threshold in (0.0, 1.0, math.nan):
        with pytest.raises(ValueError, match="cfmm_threshold"):
            method.set_coulomb("cfmm", cfmm_threshold=threshold)
    assert (method.cfmm_order, method.cfmm_threshold) == (5, 1e-7)


def test_ghf_coulomb_matrix_requires_completed_solve_and_owns_data():
    method = atv.scf.GHF("6-31G", 2)
    with pytest.raises(RuntimeError, match="converged"):
        method.coulomb_matrix()
    method.calc_energy(h2_frame())
    saved = method.coulomb_matrix()
    method.set_coulomb("cfmm")
    method.calc_energy(h2_frame(0.8))
    assert not np.allclose(saved, method.coulomb_matrix())
    with pytest.raises((RuntimeError, ValueError)):
        method.calc_energy(molpy.Frame())
    with pytest.raises(RuntimeError, match="converged"):
        method.coulomb_matrix()


def test_ghf_cfmm_mixed_spin_energy_and_spatial_coulomb():
    # PySCF 2.15.1 direct GHF, Cartesian 6-31G, neutral, spin=0, no symmetry.
    # Triangles in Å. Hcore charge guess with moments rotated by pi/3 per AO.
    # kernel(dm0), DIIS 8 from cycle 0, damping 0, 1e-13 Ha / 1e-11 gradient.
    # get_jk(dm, hermi=0)[0][:12,:12] with gto.mole.NORMALIZE_GTO=False to keep the
    # published contraction coefficients (S00 = 1.0000000284768251).
    xyz = np.array([(x, y, z) for z in (0.0, 40.0) for x, y in ((0.0, 0.0), (1.4, 0.0), (0.7, 0.7 * np.sqrt(3)))])
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    for key, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, column.copy())
    atoms.insert("atomic_number", np.ones(6, dtype=np.uint32))
    atoms.insert("mass", np.full(6, 1.008))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(200.0)
    method = atv.scf.GHF("6-31G", 6, max_iter=1000, spin_rotation=np.pi / 3)
    method.set_threads(1)
    method.set_coulomb("cfmm")
    method.set_max_memory_mb(0.0)
    # Several stationary points lie within 0.01 Ha. Early extrapolation lets rounding choose one.
    method.set_diis(8, start=30)
    method.set_damping(0.5)
    method.set_convergence(1e-11, residual=1e-10)
    method.calc_energy(frame)
    assert method.converged() and method.residual_tol == 1e-10
    assert method.energy() == pytest.approx(-2.9876505942521283, abs=1e-8)
    reference = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/ghf_cfmm_j.npy")
    np.testing.assert_allclose(method.coulomb_matrix(), reference, rtol=0, atol=1e-8)
    ab = method.spin_density_block()
    assert np.linalg.norm(ab) > 1e-6
    np.testing.assert_allclose(ab.T, method.spin_density_block("beta", "alpha"), rtol=0, atol=1e-13)


def test_ghf_density_requires_converged_result():
    method = scf.GHF("STO-3G", n_electrons=2, spin_rotation=0.0)
    assert method.guess_spin_rotation == 0.0
    with pytest.raises(RuntimeError, match="converged"):
        method.spin_density_block()


def test_rhf_fit_selectors_reject_unknown_names():
    rhf = scf.RHF("def2-SVP")
    assert rhf.density_fitting == "none"
    assert rhf.aux_basis == "def2-universal-jkfit"
    with pytest.raises(ValueError, match="mode must"):
        rhf.set_density_fitting("K")
    with pytest.raises(ValueError, match="aux_basis"):
        rhf.set_density_fitting("JK", aux_basis="def2-SVP")
    assert rhf.density_fitting == "none"


def test_mp2_rebuilds_reference_fit_for_each_run():
    rhf = scf.RHF("def2-SVP", tol=1e-12)
    rhf.set_threads(1)
    rhf.set_convergence(rhf.tol, residual=1e-11)
    mp = scf.MP2(rhf)
    for mode, distance in (("JK", 0.74), ("JK", 0.82), ("J", 0.82), ("none", 0.82)):
        rhf.set_density_fitting(mode, aux_basis="def2-universal-jkfit")
        frame = h2_frame(distance)
        result = mp.calc_energy(frame)
        fresh = scf.RHF("def2-SVP", tol=1e-12)
        fresh.set_convergence(fresh.tol, residual=rhf.residual_tol)
        fresh.set_threads(1)
        fresh.set_density_fitting(mode)
        assert result.e_tot == pytest.approx(scf.MP2(fresh).calc_energy(h2_frame(distance)).e_tot, abs=1e-11)
        assert result.ri == (mode != "none")
        assert result.e_corr == pytest.approx(result.e_corr_os + result.e_corr_ss, abs=1e-12)
        assert result.e_tot == pytest.approx(rhf.energy() + result.e_corr, abs=1e-12)
        assert frame.meta["energy"] == pytest.approx(result.e_tot * 27.211386245988, abs=1e-8)
    rhf.set_density_fitting("JK")
    mp.set_frozen(1)
    empty = mp.calc_energy(h2_frame())
    assert empty.ri and empty.frozen == 1 and empty.e_corr == 0


_HAS_CUDA = "CudaRHF" in scf.__all__


@pytest.mark.parametrize("prefix", ["", "Cuda"] if _HAS_CUDA else [""])
def test_mp2_publishes_correlated_total_and_retains_rhf_energy(prefix):
    frame = h2_frame()
    rhf = getattr(scf, prefix + "RHF")("STO-3G", tol=1e-12)
    if not prefix:
        rhf.set_threads(1)
    method = getattr(scf, prefix + "MP2")(rhf)
    result = method.calc_energy(frame)
    if prefix:
        assert rhf.last_scf_on_device()
    assert isinstance(result, scf.MP2Result)
    assert result.frozen == 0 and not result.ri
    assert rhf.converged() and result.e_corr < 0
    assert result.e_corr == pytest.approx(result.e_corr_os + result.e_corr_ss, abs=1e-12)
    assert result.e_tot == pytest.approx(rhf.energy() + result.e_corr, abs=1e-12)
    assert frame.meta["energy"] == pytest.approx(result.e_tot * 27.211386245988, abs=1e-8)
    for key, value in (("fx", 0.125), ("fy", -0.25), ("fz", 0.5)):
        np.testing.assert_array_equal(np.asarray(frame["atoms"][key]), np.full(2, value))

    first = result.e_tot
    assert method.calc_energy(h2_frame(0.90)).e_tot != pytest.approx(first)
    assert result.e_tot == first
    assert method.calc_energy(h2_frame()).e_tot == pytest.approx(first, abs=1e-10)

    real = h2_frame()
    real.meta["units_style"] = "real"
    repeated = method.calc_energy(real)
    assert repeated.e_tot == pytest.approx(first, abs=1e-10)
    assert rhf.energy() == pytest.approx(first - result.e_corr, abs=1e-10)
    assert real.meta["units_style"] == "real"
    assert real.meta["energy"] == pytest.approx(first * 27.211386245988 * 23.060547830619, abs=1e-8)


@pytest.mark.parametrize(
    "reference, constructor",
    [(scf.UHF, scf.UMP2), (scf.ROHF, scf.ROMP2), (scf.UHF, scf.MP2), (scf.ROHF, scf.MP2)],
)
def test_mp2_open_shell_retains_reference_and_recomputes_energy(reference, constructor):
    mf = reference("STO-3G", 9, 7, tol=1e-12, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_convergence(mf.tol, residual=1e-11)
    mf.set_diis(12, start=5)
    method = constructor(mf)
    frame = diatomic_frame(1.2075, element=8, mass=15.999)
    result = method.calc_energy(frame)
    assert isinstance(result, scf.MP2Result)
    assert method.frozen == result.frozen == 0 and not result.ri
    assert mf.converged() and result.e_corr_ss < 0 and result.e_corr_os < 0
    assert result.e_corr == pytest.approx(result.e_corr_os + result.e_corr_ss, abs=1e-12)
    assert result.e_tot == pytest.approx(mf.energy() + result.e_corr, abs=1e-12)
    assert frame.meta["energy"] / 27.211386245988 == pytest.approx(result.e_tot, abs=1e-12)
    del mf
    gc.collect()
    stretched = diatomic_frame(1.25, element=8, mass=15.999)
    assert method.calc_energy(stretched).e_tot != pytest.approx(result.e_tot)
    assert method.calc_energy(frame).e_tot == pytest.approx(result.e_tot, abs=1e-10)


@pytest.mark.parametrize("reference", [scf.UHF, scf.ROHF])
def test_mp2_open_shell_scales_spins_and_rejects_frozen_core(reference):
    method = scf.MP2(reference("STO-3G", 1, 1))
    method.set_spin_scaling(1.2, 1 / 3)
    result = method.calc_energy(h2_frame())
    # One pair of opposite spins, so only that scale enters.
    assert result.e_corr == pytest.approx(1.2 * result.e_corr_os, abs=1e-14)
    assert result.e_corr < result.e_corr_os < 0
    with pytest.raises(ValueError, match="frozen"):
        method.set_frozen(-1)
    method.set_frozen(1)
    with pytest.raises(ValueError, match="frozen-core"):
        method.calc_energy(h2_frame())


# PySCF 2.15.1, Cartesian all-electron ROHF with the settings below, in Å.
# mp.ROMP2(mf).kernel(with_t2=False) reports HF, OS, SS, singles, corr, total [Ha].
@pytest.mark.parametrize(
    "system,na,nb,expected",
    [
        (
            "OH",
            5,
            4,
            (
                -75.36184864621117,
                -0.06861232623100,
                -0.02089422279696,
                -0.00065265449754,
                -0.09015920352550,
                -75.45200784973667,
            ),
        ),
        (
            "O2",
            9,
            7,
            (
                -149.52799663394612,
                -0.17228108653505,
                -0.08766371173850,
                -0.01040347921651,
                -0.27034827749006,
                -149.79834491143617,
            ),
        ),
        (
            "H2O",
            5,
            5,
            (
                -75.98397447272194,
                -0.09869765789494,
                -0.03015325932730,
                -9.117539960270183e-22,
                -0.12885091722224,
                -76.11282538994418,
            ),
        ),
    ],
)
def test_romp2_semicanonical_spin_energies(system, na, nb, expected):
    if system == "H2O":
        frame = water_frame()
    elif system == "OH":
        frame = diatomic_frame(0.96966, element=8, mass=15.999)
        frame["atoms"]["atomic_number"] = np.array([8, 1], dtype=np.uint32)
        frame["atoms"]["mass"] = np.array([15.999, 1.008])
    else:
        frame = diatomic_frame(1.2075, element=8, mass=15.999)
    mf = atv.scf.ROHF("6-31G", na, nb, tol=1e-12, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_convergence(mf.tol, residual=1e-10)
    mf.set_diis(12, start=1)
    mf.set_damping(0.0)
    method = atv.scf.MP2(mf)
    method.set_semicanonical(True)
    assert method.semicanonical
    result = method.calc_energy(frame)
    assert mf.converged()
    values = (mf.energy(), result.e_corr_os, result.e_corr_ss, result.e_corr_singles, result.e_corr, result.e_tot)
    np.testing.assert_allclose(values, expected, atol=1e-8, rtol=0)
    assert frame.meta["energy"] / 27.211386245988 == pytest.approx(result.e_tot, abs=1e-12, rel=0)
    if na == nb:
        # Independent RHF + RMP2, same geometry, basis and thresholds.
        np.testing.assert_allclose(
            values,
            (-75.98397447272197, -0.09869765789493, -0.03015325932729, 0.0, -0.12885091722222, -76.11282538994419),
            atol=1e-8,
            rtol=0,
        )
        assert abs(result.e_corr_singles) < 1e-12
    else:
        assert result.e_corr_singles < -1e-8
    with pytest.raises(AttributeError):
        result.e_corr_singles = 0.0
    with pytest.raises(AttributeError):
        method.semicanonical = False


def test_romp2_restores_diagonal_convention_on_same_reference():
    frame = diatomic_frame(1.2075, element=8, mass=15.999)
    frame.meta["units_style"] = "real"
    mf = atv.scf.ROHF("STO-3G", 9, 7, tol=1e-12, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_convergence(mf.tol, residual=1e-10)
    mf.set_diis(12, start=1)
    mf.set_damping(0.0)
    method = atv.scf.ROMP2(mf)
    assert not method.semicanonical
    # PySCF 2.15.1, O2 triplet at 1.2075 Å. Same inputs as above in STO-3G.
    # mp.UMP2(mf).set(exclude_t1=True) and mp.ROMP2(mf), respectively.
    diagonal = (-147.63216699068235, -0.04970697421015, -0.04701174217286, 0.0, -0.09671871638301, -147.72888570706536)
    rotated = (
        -147.63216699068235,
        -0.04997024907486,
        -0.04684148990724,
        -0.00107208569086,
        -0.09788382467296,
        -147.73005081535530,
    )
    for enabled, expected in ((None, diagonal), (True, rotated), (False, diagonal)):
        if enabled is not None:
            method.set_semicanonical(enabled)
        result = method.calc_energy(frame)
        values = (mf.energy(), result.e_corr_os, result.e_corr_ss, result.e_corr_singles, result.e_corr, result.e_tot)
        np.testing.assert_allclose(values, expected, atol=1e-8, rtol=0)
        if not enabled:
            assert result.e_corr_singles == 0.0
        assert frame.meta["energy"] == pytest.approx(result.e_tot * 27.211386245988 * 23.060547830619, abs=1e-8, rel=0)


# PySCF 2.15.1, Cartesian 6-31G, doublet ROHF (5 alpha, 4 beta), MINAO,
# CDIIS(12), 1e-12 Ha and 1e-10 residual. At each displacement start from
# both center densities, retain shared C, use diag(C.T F_spin C) and
# mp.UMP2(...).set(exclude_t1=True).kernel(with_t2=False). Negative central
# differences at 1e-4 and 2e-4 Bohr, respectively, in Ha/Bohr.
@pytest.mark.parametrize(
    "charge,constructor,hf,total,small,large",
    [
        (
            0,
            scf.ROMP2,
            -75.36184864621117,
            -75.45147724518384,
            [[7.10543e-11, 7.10543e-11, -0.01973490988405], [2.84217e-10, 1.42109e-10, 0.01973491016827]],
            [[0, -7.10543e-11, -0.01973491905005], [3.55271e-11, 3.55271e-11, 0.01973491890794]],
        ),
        (
            1,
            scf.MP2,
            -75.5784259669895,
            -75.66980610551285,
            [
                [7.10543e-11, 7.10543e-11, 0.03139755435200],
                [-2.84217e-10, 0.05699504008305, -0.01569877611018],
                [2.84217e-10, -0.05699504029621, -0.01569877625229],
            ],
            [
                [1.42109e-10, 1.42109e-10, 0.03139755804682],
                [1.42109e-10, 0.05699504420420, -0.01569877724705],
                [1.06581e-10, -0.05699504434631, -0.01569877721153],
            ],
        ),
    ],
)
def test_romp2_forces_preserve_center(charge, constructor, hf, total, small, large):
    if charge:
        frame = water_frame()
        frame.meta["units_style"] = "real"
    else:
        frame = diatomic_frame(0.96966, element=8, mass=15.999)
        frame["atoms"]["atomic_number"] = np.array([8, 1], dtype=np.uint32)
        frame["atoms"]["mass"] = np.array([15.999, 1.008])
    xyz = np.column_stack([frame["atoms"][k] for k in "xyz"])
    scale = 23.060547830619 if charge else 1.0
    mf = scf.ROHF("6-31G", 5, 4, charge=charge, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_diis(12, start=1)
    mf.set_damping(0.0)
    method = constructor(mf)
    tolerances = mf.tol, mf.residual_tol
    for _ in range(2):
        forces = method.calc_forces(frame)
        for expected in (small, large):
            np.testing.assert_allclose(forces / (27.211386245988 * 1.8897261245650618), expected, atol=1e-6, rtol=0)
        columns = np.column_stack([frame["atoms"][k] for k in ("fx", "fy", "fz")])
        np.testing.assert_allclose(columns, forces * scale, atol=1e-10, rtol=0)
        np.testing.assert_array_equal(np.column_stack([frame["atoms"][k] for k in "xyz"]), xyz)
        assert frame.meta["energy"] / (27.211386245988 * scale) == pytest.approx(total, abs=1e-8, rel=0)
        assert mf.energy() == pytest.approx(hf, abs=1e-8, rel=0)
        assert mf.converged() and (mf.tol, mf.residual_tol) == tolerances
    assert method.calc_energy(frame).e_corr_singles == 0.0


def test_romp2_forces_resolve_small_open_shell_rotations():
    # PySCF 2.15.1, same diagonal recipe as above at h=1e-4 Bohr,
    # STO-3G doublet OH + water. Scale displaced CDIIS errors by 1e5
    # before the Gram solve, keeping conv_tol_grad=1e-10.
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([8, 1, 8, 1, 1], dtype=np.uint32))
    atoms.insert("mass", np.array([15.999, 1.008, 15.999, 1.008, 1.008]))
    atoms.insert("x", np.zeros(5))
    atoms.insert("y", np.array([0.0, 0.0, 0.0, 0.7572, -0.7572]))
    atoms.insert("z", np.array([0.1173, -0.85236, 4.1173, 3.5308, 3.5308]))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(40.0)
    mf = scf.ROHF("STO-3G", 10, 9, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_diis(12, start=1)
    mf.set_damping(0.0)
    forces = scf.ROMP2(mf).calc_forces(frame)
    norm = np.linalg.norm(forces) / (27.211386245988 * 1.8897261245650618)
    assert norm == pytest.approx(0.1649669051479182, abs=1e-6, rel=0)
    assert frame.meta["energy"] / 27.211386245988 == pytest.approx(-149.37724285533926, abs=1e-8, rel=0)


def test_romp2_forces_restore_thresholds_after_failure():
    mf = scf.ROHF("6-31G", 5, 4, charge=1, max_iter=1)
    mf.set_convergence(1e-8, residual=1e-7)
    with pytest.raises(ValueError, match="did not converge"):
        scf.ROMP2(mf).calc_forces(water_frame())
    assert (mf.tol, mf.residual_tol) == (1e-8, 1e-7)


def test_mp2_reference_dispatch():
    for mf in (scf.RHF("STO-3G"), scf.UHF("STO-3G", 1, 1)):
        assert not hasattr(scf.MP2(mf), "set_semicanonical")
    assert isinstance(scf.MP2(rhf=scf.RHF("STO-3G")), scf.MP2)
    assert isinstance(scf.MP2(scf.GHF("STO-3G", 2)), scf.GMP2)
    with pytest.raises(TypeError, match="requires"):
        scf.MP2(scf.ComplexGHF("STO-3G"))


def test_cpu_mp3_publishes_correlated_total_and_retains_rhf_energy():
    frame = h2_frame()
    rhf = scf.RHF("STO-3G", tol=1e-12)
    rhf.set_threads(1)
    result = scf.MP3(rhf).calc_energy(frame)
    assert isinstance(result, scf.MP3Result)
    assert result.frozen == 0 and rhf.converged()
    # H2/STO-3G, MP3 on the RHF orbitals and integrals of PySCF 2.14.
    assert result.e_corr_mp2 == pytest.approx(-0.013138073590, abs=1e-6)
    assert result.e_corr_mp3 == pytest.approx(-0.004836072637, abs=1e-6)
    assert result.e_corr == pytest.approx(result.e_corr_mp2 + result.e_corr_mp3, abs=1e-12)
    assert result.e_tot == pytest.approx(rhf.energy() + result.e_corr, abs=1e-12)
    assert frame.meta["energy"] == pytest.approx(result.e_tot * 27.211386245988, abs=1e-8)
    for key, value in (("fx", 0.125), ("fy", -0.25), ("fz", 0.5)):
        np.testing.assert_array_equal(np.asarray(frame["atoms"][key]), np.full(2, value))


def test_cpu_mp4_all_electron_h2():
    # H2 at 0.74 Å, STO-3G, MP diagrams on PySCF 2.14.0 RHF orbitals and ao2mo integrals.
    rhf = atv.scf.RHF("STO-3G", tol=1e-12, max_iter=100)
    rhf.set_threads(1)
    result = atv.scf.MP4(rhf).calc_energy(h2_frame())
    assert result.frozen == 0 and rhf.converged()
    assert rhf.energy() == pytest.approx(-1.116759307396, abs=1e-7, rel=0)
    assert result.e_corr_mp2 == pytest.approx(-0.013138073590, abs=1e-6, rel=0)
    assert result.e_corr_mp3 == pytest.approx(-0.004836072637, abs=1e-6, rel=0)
    assert result.e_corr_mp4 == pytest.approx(-0.001711078792, abs=1e-6, rel=0)
    assert result.e_corr == pytest.approx(-0.019685225019, abs=1e-6, rel=0)
    assert result.e_tot == pytest.approx(-1.136444532416, abs=1e-6, rel=0)


# PySCF 2.15.1, neutral singlet water_frame in Å × 1.8897261245650618,
# Cartesian STO-3G, RHF settings below, conv_tol_grad=1e-8. Apply
# direct_spin1.contract_2e with h1e_for_cas after freezing 0 or 1 MO.
# For t=RH|0>, u=(H-H00+Δ)t, R=1/Δ off reference, sum u²/Δ by
# excitation rank and subtract E2 ||t||² from Q. The independent
# third-order wavefunction recurrence gives the same fourth-order sum.
@pytest.mark.parametrize(
    "frozen, expected",
    [
        (
            0,
            {
                "e_corr_mp2": -0.03554565167143409,
                "e_corr_mp3": -0.009606664175377394,
                "e_corr_mp4": -0.002912485363608571,
                "e_corr_s": -0.00009642375288808278,
                "e_corr_d": -0.00301429253442037,
                "e_corr_t": -0.00004764767056618751,
                "e_corr_q": 0.0002458785942660878,
                "e_corr": -0.04806480121042006,
                "e_tot": -75.0110879396733,
            },
        ),
        (
            1,
            {
                "e_corr_mp2": -0.035445941221914946,
                "e_corr_mp3": -0.00962435655453976,
                "e_corr_mp4": -0.002915358759073048,
                "e_corr_s": -0.00009556112037985099,
                "e_corr_d": -0.003017110083550228,
                "e_corr_t": -0.00004765626551868116,
                "e_corr_q": 0.00024496871037570534,
                "e_corr": -0.047985656535527756,
                "e_tot": -75.01100879499842,
            },
        ),
    ],
)
def test_cpu_mp4_water_channels(frozen, expected):
    frame = water_frame()
    rhf = scf.RHF("STO-3G", tol=1e-12, max_iter=200)
    rhf.set_threads(1)
    rhf.set_init_guess("hcore")
    rhf.set_diis(8, start=1)
    rhf.set_damping(0.0)
    rhf.set_convergence(1e-12, residual=1e-8)
    method = atv.scf.MP4(rhf)
    method.set_frozen(frozen)
    result = method.calc_energy(frame)
    assert isinstance(result, atv.scf.MP4Result)
    assert rhf.converged() and method.frozen == result.frozen == frozen
    assert rhf.energy() == pytest.approx(-74.96302313846289, abs=1e-8, rel=0)
    for field, value in expected.items():
        assert getattr(result, field) == pytest.approx(value, abs=1e-8, rel=0), field
    for field in (*expected, "frozen"):
        with pytest.raises(AttributeError):
            setattr(result, field, 0)
    channels = result.e_corr_s + result.e_corr_d + result.e_corr_t + result.e_corr_q
    assert result.e_corr_mp4 == pytest.approx(channels, abs=1e-12)
    assert result.e_corr == pytest.approx(result.e_corr_mp2 + result.e_corr_mp3 + channels, abs=1e-12)
    assert result.e_tot == pytest.approx(rhf.energy() + result.e_corr, abs=1e-12)
    assert frame.meta["energy"] == pytest.approx(result.e_tot * 27.211386245988, abs=1e-8, rel=0)


@pytest.mark.parametrize(
    "name, components",
    [
        ("MP2", ("e_corr_os", "e_corr_ss")),
        ("MP3", ("e_corr_mp2", "e_corr_mp3")),
        ("MP4", ("e_corr_mp2", "e_corr_mp3", "e_corr_mp4")),
    ],
)
def test_cpu_correlation_keeps_reference_alive_and_checks_frozen_occupation(name, components):
    cls = getattr(scf, name)
    rhf = scf.RHF("STO-3G")
    rhf.set_threads(1)
    method = cls(rhf)
    method.set_frozen(1)
    del rhf
    result = method.calc_energy(h2_frame())
    assert method.frozen == result.frozen == 1
    assert result.e_corr == 0.0
    assert all(getattr(result, field) == 0.0 for field in components)

    with pytest.raises(ValueError, match="frozen"):
        method.set_frozen(-1)
    method.set_frozen(2)
    frame = h2_frame()
    with pytest.raises(ValueError, match="frozen"):
        method.calc_energy(frame)
    assert frame.meta["energy"] == -314.15


@pytest.mark.parametrize(
    "scales, expected_corr",
    [
        (None, -0.035545651646918),
        ((1.0, 1.0), -0.035545651646918),
        ((1.2, 1 / 3), -0.040895594622714),
        ((1.3, 0.0), -0.043570566110612),
        ((0.25, 1.75), -0.011931160254476714),
        ((0.0, 1.0), -0.002029831561832),
    ],
)
def test_mp2_spin_scaling(scales, expected_corr):
    # PySCF 2.15.1
    frame = water_frame()
    rhf = scf.RHF("STO-3G", tol=1e-12)
    rhf.set_threads(1)
    rhf.set_convergence(rhf.tol, residual=1e-8)
    method = scf.MP2(rhf)
    if scales is not None:
        method.set_spin_scaling(*scales)
    result = method.calc_energy(frame)
    hf = -74.96302313846287
    np.testing.assert_allclose(
        [rhf.energy(), result.e_corr_os, result.e_corr_ss, result.e_corr, result.e_tot],
        [hf, -0.033515820085086, -0.002029831561832, expected_corr, hf + expected_corr],
        atol=1e-8,
        rtol=0,
    )
    assert frame.meta["energy"] == pytest.approx(result.e_tot * 27.211386245988, abs=1e-8, rel=0)
    assert (method.os_scale, method.ss_scale) == (scales or (1.0, 1.0))


def test_mp2_setters_check_their_values():
    method = scf.MP2(scf.RHF("STO-3G"))
    method.set_frozen(1)
    method.set_spin_scaling(os_scale=1.0, ss_scale=0.0)
    result = method.calc_energy(water_frame())
    assert method.frozen == result.frozen == 1
    assert method.os_scale == 1.0 and result.e_corr == result.e_corr_os < 0
    for name in ("os_scale", "ss_scale"):
        with pytest.raises(AttributeError):
            setattr(method, name, 2.0)
    for invalid in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="finite"):
            method.set_spin_scaling(invalid, 1.0)
        with pytest.raises(ValueError, match="finite"):
            method.set_spin_scaling(1.0, invalid)
    assert (method.os_scale, method.ss_scale) == (1.0, 0.0)


@pytest.mark.skipif(not _HAS_CUDA, reason="extension built without CUDA HF")
def test_mp2_cuda_dispatch_scales_spins():
    method = scf.MP2(scf.CudaRHF("STO-3G", tol=1e-12))
    assert isinstance(method, scf.CudaMP2)
    method.set_spin_scaling(1.2, 1 / 3)
    result = method.calc_energy(water_frame())
    assert result.e_corr == pytest.approx(1.2 * result.e_corr_os + result.e_corr_ss / 3, abs=1e-12)


def water_frame():
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
    atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
    atoms.insert("x", np.zeros(3))
    atoms.insert("y", np.array([0.0, 0.7572, -0.7572]))
    atoms.insert("z", np.array([0.1173, -0.4692, -0.4692]))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(40.0)
    return frame


@pytest.mark.parametrize("guess", ["hcore", "minao", "huckel", "sap"])
def test_init_guess_round_trip_and_invalid_name(guess):
    method = atv.scf.RHF("6-31G")
    method.set_init_guess(guess)
    assert method.init_guess == guess
    with pytest.raises(ValueError, match="init_guess"):
        method.set_init_guess("hueckel")
    assert method.init_guess == guess
    with pytest.raises(AttributeError):
        method.init_guess = guess


def test_sap_explicit_grid_and_rhf_initial_density():
    method = atv.scf.RHF("STO-3G", max_iter=1)
    method.set_init_guess("sap")
    method.set_grid(150, 770)
    assert (method.grid, method.n_radial, method.n_angular) == ("SG0", 150, 770)
    frame = h2_frame()
    density, overlap = method.initial_density(frame, with_overlap=True)
    assert density.shape == overlap.shape == (2, 2)
    result = method.calc_energy(frame)
    assert method.iterations() == 1
    # H2 reference determinant from SelectedSpace.ApplyGivesH2ReferenceResidual.
    assert result.energy_ha == pytest.approx(-1.1167593073964255, abs=1e-8, rel=0)


def test_huckel_uhf_initial_density():
    method = atv.scf.UHF("STO-3G", 1, 1)
    method.set_init_guess("huckel")
    assert method.init_guess == "huckel"
    alpha, beta, overlap = method.initial_density(h2_frame(), with_overlap=True)
    assert alpha.shape == beta.shape == overlap.shape == (2, 2)


def test_huckel_rejects_missing_vsip():
    method = atv.scf.RHF("6-31G")
    method.set_init_guess("huckel")
    with pytest.raises(ValueError, match=r"VSIP.*Z=20"):
        method.initial_density(diatomic_frame(4.0, element=20, mass=40.078))


@pytest.mark.parametrize("guess", ["huckel", "sap"])
def test_initial_guess_rejects_ghost_centers(guess):
    method = atv.scf.RHF("6-31G")
    method.set_init_guess(guess)
    method.set_ghost_atoms([1, 2])
    with pytest.raises(ValueError, match="ghost atoms"):
        method.initial_density(water_frame())


@pytest.mark.parametrize("guess", ["huckel", "sap"])
def test_ghf_rejects_spin_balanced_guess(guess):
    method = atv.scf.GHF("STO-3G", n_electrons=2)
    method.set_init_guess(guess)
    with pytest.raises(ValueError, match="GHF supports InitGuess::Hcore"):
        method.calc_energy(h2_frame())


def test_cpu_casscf_keeps_reference_alive_and_recomputes_geometry():
    method = scf.CASSCF(scf.RHF("STO-3G", tol=1e-12), ncas=2, nelecas=2)
    gc.collect()
    first = method.calc_energy(h2_frame())
    density = first.density
    second = method.calc_energy(h2_frame(1.1))
    assert density.shape == (2, 2)
    np.testing.assert_allclose(density, density.T, atol=1e-14, rtol=0)
    np.testing.assert_array_equal(density, first.density)
    assert not np.allclose(density, second.density)
    density.fill(0)
    assert first.density[0, 0] > 0
    with pytest.raises(AttributeError):
        first.density = density
    assert isinstance(first, scf.CASSCFResult)
    assert first.converged and first.iterations == 1
    assert (first.ncore, first.ncas, first.nelecas) == (0, 2, 2)
    assert first.e_casscf != second.e_casscf
    for field in ("e_casscf", "e_corr", "ncore", "ncas", "nelecas", "converged", "iterations", "lowest_curvature"):
        with pytest.raises(AttributeError):
            setattr(first, field, getattr(first, field))


@pytest.mark.parametrize("style,ev_factor", [("electronic", 1.0), ("real", 23.060547830619)])
def test_cpu_casscf_writes_optimized_total_in_frame_units(style, ev_factor):
    frame = water_frame()
    frame.meta["units_style"] = style
    rhf = scf.RHF("STO-3G", tol=1e-12)
    result = scf.CASSCF(rhf, 2, 2).calc_energy(frame)
    assert result.converged and result.iterations >= 2
    assert result.density.shape == (7, 7)
    np.testing.assert_allclose(result.density, result.density.T, atol=1e-14, rtol=0)
    assert (result.ncore, result.ncas, result.nelecas) == (4, 2, 2)
    assert result.e_corr < 0
    assert result.e_casscf == pytest.approx(rhf.energy() + result.e_corr, abs=1e-12)
    assert frame.meta["units_style"] == style
    assert frame.meta["energy"] == pytest.approx(result.e_casscf * 27.211386245988 * ev_factor, abs=1e-8)


def test_cpu_casscf_reports_the_curvature_of_the_stationary_point():
    # The symmetric start of water ends on a saddle point: a lower one appears off the symmetry.
    saddle = scf.CASSCF(scf.RHF("STO-3G", tol=1e-12), 4, 4).calc_energy(water_frame())
    assert saddle.converged
    assert saddle.lowest_curvature < -0.01
    # The full valence space of hydrogen leaves no orbital rotation.
    assert scf.CASSCF(scf.RHF("STO-3G", tol=1e-12), 2, 2).calc_energy(h2_frame()).lowest_curvature is None


def test_cpu_casscf_refreshes_reference_populations():
    rhf = scf.RHF("STO-3G", tol=1e-12)
    method = scf.CASSCF(rhf, 2, 2)
    hydrogen = h2_frame()
    method.calc_energy(hydrogen)
    np.testing.assert_allclose(rhf.lowdin_charge(hydrogen), [0, 0], atol=1e-12)

    water = water_frame()
    method.calc_energy(water)
    charges = rhf.lowdin_charge(water)
    rhf.calc_energy(water)
    np.testing.assert_allclose(charges, rhf.lowdin_charge(water), atol=1e-12)


def test_cpu_casscf_rejects_invalid_reference_and_active_space():
    with pytest.raises(TypeError):
        scf.CASSCF(scf.UHF("STO-3G", n_alpha=1, n_beta=1), 2, 2)
    rhf = scf.RHF("STO-3G")
    with pytest.raises(ValueError, match="ncas"):
        scf.CASSCF(rhf, 0, 2)
    with pytest.raises(ValueError, match="nelecas"):
        scf.CASSCF(rhf, 2, 1)
    method = scf.CASSCF(rhf, 2, 2)
    with pytest.raises(ValueError, match="tol"):
        method.set_convergence(0)
    with pytest.raises(ValueError, match="max_iter"):
        method.set_max_iter(0)
    assert (method.tol, method.max_iter) == (1e-8, 50)
    with pytest.raises(ValueError, match="exceeds n_mo"):
        scf.CASSCF(rhf, 3, 2).calc_energy(h2_frame())
    # A nonzero core makes ncore + INT_MAX overflow a signed int.
    with pytest.raises(ValueError, match="exceeds n_mo"):
        scf.CASSCF(rhf, np.iinfo(np.intc).max, 0).calc_energy(h2_frame())


def test_cpu_casscf_exhausted_macroiterations_preserve_frame():
    frame = water_frame()
    frame.meta["energy"] = -314.15
    rhf = scf.RHF("STO-3G", tol=1e-12)
    rhf.calc_energy(h2_frame())
    method = scf.CASSCF(rhf, 2, 2)
    method.set_max_iter(1)
    with pytest.raises(ValueError, match="orbital gradient did not converge"):
        method.calc_energy(frame)
    assert frame.meta["energy"] == -314.15
    with pytest.raises(RuntimeError, match="requires a converged solve"):
        rhf.lowdin_charge(frame)


def shifted_water(basis, shift, cycles):
    method = scf.RHF(basis, tol=1e-12, max_iter=cycles)
    method.set_init_guess("hcore")
    method.set_damping(0.0)
    method.set_diis(8, start=1)
    method.set_convergence(method.tol, residual=1e-8)
    method.set_level_shift(shift)
    method.calc_energy(water_frame())
    return method


# PySCF 2.15.1
@pytest.mark.parametrize(
    "basis, reference",
    [
        ("STO-3G", -74.96302313846289),
        ("6-31G", -75.98397447272188),
    ],
)
def test_rhf_level_shift_preserves_physical_energy(basis, reference):
    energies = []
    for shift in (0.0, 0.5, 2.0):
        method = shifted_water(basis, shift, 200)
        assert method.converged() and 0 < method.iterations() <= 200
        assert method.energy() == pytest.approx(reference, abs=1e-8)
        energies.append(method.energy())
    assert max(energies) - min(energies) < 1e-9


@pytest.mark.parametrize(
    "basis, first",
    [
        ("STO-3G", [-74.94578796107844, -74.79911550040602, -74.06075985372465]),
        ("6-31G", [-70.82779716915411, -73.53958112325125, -74.98557329804144]),
    ],
)
def test_rhf_level_shift_changes_first_update(basis, first):
    # Iteration one evaluates the core guess. Two evaluates its successor.
    for shift, reference in zip((0.0, 0.5, 2.0), first, strict=True):
        method = shifted_water(basis, shift, 2)
        assert not method.converged() and method.iterations() == 2
        assert method.energy() == pytest.approx(reference, abs=1e-8)
    assert abs(first[0] - first[2]) > 0.1
    assert shifted_water(basis, 0.0, 2).energy() != pytest.approx(first[2], abs=1e-8)


def test_rhf_diis_error_requires_latest_converged_result():
    method = scf.RHF("STO-3G")
    with pytest.raises(RuntimeError, match="DIIS error"):
        _ = method.diis_error
    assert method.calc_energy(water_frame()).converged
    assert 0 < method.diis_error < method.residual_tol
    with pytest.raises(AttributeError):
        method.diis_error = 0.0
    with pytest.raises(RuntimeError, match=r"molpy\.Frame"):
        method.calc_energy(object())
    with pytest.raises(RuntimeError, match="DIIS error"):
        _ = method.diis_error
    method.set_max_iter(1)
    assert not method.calc_energy(water_frame()).converged
    with pytest.raises(RuntimeError, match="DIIS error"):
        _ = method.diis_error


# PySCF 2.15.1 RHF.kernel() [Ha], Cartesian STO-3G, neutral singlet, MINAO,
# CDIIS(8) from cycle 1, SciPy 1.18.1 EVD for DIIS only, no shift or damping,
# max_cycle=200, conv_tol=1e-12, conv_tol_grad=residual. Repeat water_frame
# every 4 Å along x. Move the second oxygen along z by dz Bohr.
@pytest.mark.parametrize(
    "waters,dz,residual,energy",
    [
        (8, 0.0, 1e-10, -599.6949297548844),
        (8, 1e-4, 1e-10, -599.6949359225832),
        (12, 0.0, 1e-10, -899.5415297217321),
        (12, 0.0, 1e-12, -899.5415297217326),
    ],
)
def test_rhf_cdiis_water_chain(waters, dz, residual, energy):
    frame = water_frame()
    monomer = frame["atoms"]
    atoms = molpy.Block()
    for key in ("atomic_number", "mass", "x", "y", "z"):
        values = np.tile(monomer[key], waters)
        if key == "x":
            values += np.repeat(4.0 * np.arange(waters), 3)
        if key == "z":
            values[3] += dz / 1.8897261245650618
        atoms.insert(key, values)
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(4.0 * waters + 20.0)
    method = scf.RHF("STO-3G", charge=0, tol=1e-12, max_iter=200)
    method.set_threads(1)
    method.set_init_guess("minao")
    method.set_diis(8, start=1)
    method.set_damping(0.0)
    method.set_level_shift(0.0)
    method.set_convergence(method.tol, residual=residual)
    result = method.calc_energy(frame)
    assert result.converged and 0 < result.iterations <= method.max_iter
    assert 0 < method.diis_error < residual
    assert result.energy_ha == pytest.approx(energy, rel=0, abs=1e-8)


@pytest.mark.parametrize("space,start,budget", [(2, 1, 5), (8, 4, 4)])
def test_rhf_run_refreshes_diis_controls(space, start, budget):
    reused, fresh = (scf.RHF("def2-SVP", tol=1e-12, max_iter=budget) for _ in range(2))
    for method in (reused, fresh):
        method.set_init_guess("hcore")
        method.set_damping(0.0)
        method.set_convergence(method.tol, residual=1e-8)
        method.set_threads(1)
    reused.set_diis(8, start=1)
    reused.calc_energy(water_frame())
    original = reused.energy()
    for method in (reused, fresh):
        method.set_diis(space, start=start)
        assert (method.diis_history, method.diis_start) == (space, start)
        method.calc_energy(water_frame())
        assert not method.converged() and method.iterations() == budget
    assert abs(original - fresh.energy()) > 1e-7
    assert reused.energy() == pytest.approx(fresh.energy(), rel=0, abs=1e-10)


@pytest.mark.parametrize("history", [8, 0])
@pytest.mark.parametrize(
    "geometry,hf,corr,total",
    [
        (h2_frame, -1.1167593073964255, -0.013138073589533015, -1.1298973809859585),
        (water_frame, -74.96302313846289, -0.035668770408161674, -74.99869190887105),
    ],
)
def test_cpu_cc2_run_publishes_correlated_energy(geometry, hf, corr, total, history):
    frame = geometry()
    rhf = atv.scf.RHF("STO-3G", tol=1e-12, max_iter=200)
    method = atv.scf.CC2(rhf)
    method.set_convergence(1e-12)
    method.set_diis(history)
    assert (method.diis_history, method.tol, method.max_iter) == (history, 1e-12, 100)
    result = method.calc_energy(frame)
    assert isinstance(result, atv.scf.CC2Result)
    assert rhf.converged() and method.converged() and result.converged
    assert rhf.iterations() > 0 and result.iterations > 0
    # PySCF RCCSD(cc2=True).
    assert (rhf.energy(), result.e_corr, result.e_tot) == pytest.approx((hf, corr, total), abs=1e-6)
    assert result.e_tot == pytest.approx(rhf.energy() + result.e_corr, abs=1e-12)
    assert frame.meta["energy"] == pytest.approx(result.e_tot * 27.211386245988, abs=1e-8)
    if geometry is water_frame:
        assert abs(result.e_corr - (-0.03554565164691782)) > 1e-6
    else:
        for key, value in (("fx", 0.125), ("fy", -0.25), ("fz", 0.5)):
            np.testing.assert_array_equal(np.asarray(frame["atoms"][key]), np.full(2, value))


def test_cpu_cc2_keeps_reference_and_recomputes_geometry():
    method = scf.CC2(scf.RHF("STO-3G", tol=1e-12))
    gc.collect()
    first = method.calc_energy(h2_frame())
    assert method.calc_energy(water_frame()).e_tot != pytest.approx(first.e_tot)
    assert method.calc_energy(h2_frame()).e_tot == pytest.approx(first.e_tot, abs=1e-12)
    with pytest.raises(AttributeError):
        method.diis_history = 0
    with pytest.raises(AttributeError):
        first.e_tot = 0.0


def test_cpu_cc2_failed_run_preserves_frame():
    frame = water_frame()
    frame.meta["energy"] = -314.15
    method = scf.CC2(scf.RHF("STO-3G"))
    method.set_max_iter(1)
    with pytest.raises(ValueError, match="amplitudes did not converge"):
        method.calc_energy(frame)
    assert frame.meta["energy"] == -314.15


@pytest.mark.parametrize("name", ["CC2", "CCSD"])
def test_coupled_cluster_setters_check_their_values(name):
    method = getattr(scf, name)(scf.RHF("STO-3G"))
    for setter, value, reason in (
        (method.set_convergence, 0.0, "tol"),
        (method.set_convergence, np.nan, "tol"),
        (method.set_max_iter, 0, "max_iter"),
        (method.set_diis, 9, "history"),
    ):
        with pytest.raises(ValueError, match=reason):
            setter(value)
    assert (method.diis_history, method.tol, method.max_iter) == (8, 1e-10, 100)


def test_cpu_cc2_divergent_jacobi_preserves_frame():
    frame = water_frame()
    frame.meta["energy"] = -314.15
    for axis in ("y", "z"):
        np.asarray(frame["atoms"][axis])[:] *= 3
    positions = {axis: np.asarray(frame["atoms"][axis]).copy() for axis in "xyz"}
    method = scf.CC2(scf.RHF("STO-3G", max_iter=200))
    method.set_diis(0)
    with pytest.raises(ValueError, match="nonfinite"):
        method.calc_energy(frame)
    assert not method.converged()
    assert frame.meta["energy"] == -314.15
    for axis, values in positions.items():
        np.testing.assert_array_equal(np.asarray(frame["atoms"][axis]), values)


def test_mp2_frozen_water_publishes_canonical_spin_sum():
    frame = water_frame()
    rhf = scf.RHF("6-31G*", tol=1e-12, max_iter=200)
    rhf.set_init_guess("hcore")
    rhf.set_convergence(rhf.tol, residual=1e-8)
    method = scf.MP2(rhf)
    method.set_frozen(1)
    result = method.calc_energy(frame)

    assert rhf.converged()
    assert result.frozen == 1 and not result.ri
    for energy in (result.e_corr, result.e_corr_os, result.e_corr_ss):
        assert np.isfinite(energy) and energy < 0
    assert result.e_corr == pytest.approx(result.e_corr_os + result.e_corr_ss, abs=1e-10)
    hf_energy = rhf.energy()
    assert result.e_tot == pytest.approx(hf_energy + result.e_corr, abs=1e-10)
    assert frame.meta["energy"] / 27.211386245988 == pytest.approx(result.e_tot, abs=1e-10)

    all_electron = scf.MP2(rhf).calc_energy(frame)
    assert rhf.converged()
    assert rhf.energy() == pytest.approx(hf_energy, abs=1e-8)
    assert result.e_corr - all_electron.e_corr > 0.002


def test_rhf_damping_rejects_invalid_fractions_without_changing_state():
    method = scf.RHF("STO-3G")
    assert method.damping == 0.0
    method.set_damping(0.4)
    assert method.damping == 0.4
    for invalid in (-0.1, 1.0, 1.1, np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="damping"):
            method.set_damping(invalid)
        assert method.damping == 0.4


@pytest.mark.parametrize("damping", [0.0, 0.1])
def test_rhf_damping_preserves_capped_h2_forces(damping):
    # PySCF 2.15.1, oniom_three/pin.jsonl, neutral equal masks, electronic[1].
    frame = h2_frame(0.13)
    frame["atoms"]["x"][1] = 0.78
    frame["atoms"]["y"][1] = 0.26
    method = scf.RHF("STO-3G", tol=1e-12, max_iter=100)
    method.set_init_guess("minao")
    method.set_convergence(method.tol, residual=1e-9)
    method.set_damping(damping)
    forces = np.asarray(method.calc_forces(frame))
    assert method.converged()
    assert abs(method.energy() + 1.1057376273113817) < 1e-8
    gradient = -forces * (0.52917721092 / 27.211386245988)
    expected = [
        [-0.08676094356965053, -0.028920314523216806, -0.014460157261608403],
        [0.08676094356965042, 0.028920314523216833, 0.014460157261608403],
    ]
    np.testing.assert_allclose(gradient, expected, atol=1e-6, rtol=0)
    assert np.linalg.norm(gradient.sum(axis=0)) < 1e-8
    for axis, key in enumerate(("fx", "fy", "fz")):
        np.testing.assert_array_equal(frame["atoms"][key], forces[:, axis])


def test_rhf_damping_changes_early_density_but_preserves_water_energy():
    # PySCF 2.15.1
    histories = []
    for damping, reference in ((0.0, -74.9630231384629), (0.4, -74.96302313846287)):
        energies = []
        for limit in (1, 2, 3, 200):
            method = scf.RHF("STO-3G", tol=1e-12, max_iter=limit)
            method.set_init_guess("hcore")
            method.set_damping(damping)
            method.set_convergence(method.tol, residual=1e-8)
            method.set_diis(8, start=5)
            method.calc_energy(water_frame())
            energies.append(method.energy())
            if limit < 200:
                assert method.iterations() == limit
        assert method.converged()
        assert abs(energies[-1] - reference) < 1e-8
        histories.append(energies)

    plain, damped = histories
    assert abs(plain[0] - damped[0]) < 1e-12
    assert abs(plain[1] - damped[1]) > 1e-6
    assert abs(plain[2] - damped[2]) > 1e-6
    assert abs(plain[3] - damped[3]) < 1e-8


@pytest.fixture(
    params=[("FCI", "RHF")] + ([("FCI", "CudaRHF"), ("CudaFCI", "CudaRHF")] if _HAS_CUDA else []),
    ids=str,
)
def fci_classes(request):
    method, reference = request.param
    return getattr(scf, method), getattr(scf, reference)


def test_fci_keeps_temporary_reference_alive_and_recomputes_geometry(fci_classes):
    fci, reference = fci_classes
    method = fci(reference("STO-3G", tol=1e-12))
    gc.collect()
    first = method.calc_energy(h2_frame())
    second = method.calc_energy(h2_frame(1.1))
    assert isinstance(first, scf.FCIResult)
    assert first.e_fci != second.e_fci
    assert first.e_corr != second.e_corr
    for field in ("e_fci", "e_corr"):
        with pytest.raises(AttributeError):
            setattr(first, field, 0.0)


def test_fci_leaves_reference_energy_on_frame(fci_classes):
    fci, reference = fci_classes
    frame = h2_frame()
    rhf = reference("STO-3G", tol=1e-12)
    result = fci(rhf).calc_energy(frame)
    for key, value in (("fx", 0.125), ("fy", -0.25), ("fz", 0.5)):
        np.testing.assert_array_equal(frame["atoms"][key], np.full(2, value))
    assert rhf.converged() and result.e_corr < 0
    assert result.e_fci == pytest.approx(rhf.energy() + result.e_corr, abs=1e-12)
    assert frame.meta["energy"] == pytest.approx(rhf.energy() * 27.211386245988, abs=1e-8)


@pytest.mark.parametrize(
    "name,args",
    [
        ("FCI", ()),
        ("CASCI", (2, 2)),
        ("CASSCF", ()),
        ("CC2", ()),
        ("NEVPT2", (2, 2)),
        ("MP2Hessian", ()),
        ("SelectedCI", ()),
        ("CCSD", ()),
        ("MP2", ()),
        ("MP3", ()),
        ("MP4", ()),
        ("RTTDHF", ()),
    ],
)
@pytest.mark.parametrize("prior", ["fresh", "water", "water_with_populations"])
def test_mulliken_tracks_rhf_reference(name, args, prior):
    rhf = scf.RHF("STO-3G")
    if prior != "fresh":
        rhf.calc_energy(water_frame())
    if prior == "water_with_populations":
        assert rhf.mulliken()[0].shape == (3,)

    if name == "CASSCF":
        method = scf.CASSCF(rhf, 2, 2)
    elif name == "MP2Hessian":
        method = scf.MP2Hessian(scf.MP2(rhf))
    elif name == "RTTDHF":
        method = scf.RTTDHF(rhf, 0.01, 1, [0, 0, 0])
    else:
        method = getattr(scf, name)(rhf)
    run = getattr(method, "calc_energy", None) or method.run
    run(h2_frame(), *args)
    assert rhf.converged()
    charges, spins = rhf.mulliken()
    np.testing.assert_allclose(charges, np.zeros(2), atol=1e-12)
    np.testing.assert_array_equal(spins, np.zeros(2))
    with pytest.raises(RuntimeError, match=r"molpy\.Frame"):
        run(object(), *args)
    with pytest.raises(RuntimeError, match="converged"):
        rhf.mulliken()


def test_cpu_fci_requires_closed_shell_rhf():
    with pytest.raises(TypeError):
        scf.FCI(scf.UHF("STO-3G", n_alpha=1, n_beta=1))
    with pytest.raises(TypeError):
        scf.FCI(scf.RHF("STO-3G"), frozen=1)


@pytest.mark.parametrize(
    "basis, cycles, reason",
    [
        ("STO-3G", 1, "SCF reference did not converge"),
        ("6-31G", 200, "N_det=1656369"),
        ("6-31G*", 200, "ncas=19"),
    ],
)
def test_cpu_fci_failure_does_not_publish_reference(basis, cycles, reason):
    frame = water_frame()
    frame.meta["energy"] = -314.15
    with pytest.raises(ValueError, match=reason):
        scf.FCI(scf.RHF(basis, tol=1e-12, max_iter=cycles)).calc_energy(frame)
    assert frame.meta["energy"] == -314.15


@pytest.mark.skipif(not _HAS_CUDA, reason="extension built without CUDA HF")
def test_cuda_fci_requires_cuda_rhf_without_frozen_orbitals():
    with pytest.raises(TypeError):
        scf.CudaFCI(scf.RHF("STO-3G"))
    with pytest.raises(TypeError):
        scf.CudaFCI(scf.CudaUHF("STO-3G", n_alpha=1, n_beta=1))
    with pytest.raises(TypeError):
        scf.CudaFCI(scf.CudaRHF("STO-3G"), frozen=1)


@pytest.mark.skipif(not _HAS_CUDA, reason="extension built without CUDA HF")
def test_cuda_fci_failure_does_not_publish_reference():
    frame = diatomic_frame(1.1, element=7, mass=14.007)
    with pytest.raises(ValueError, match="N_det=14400"):
        scf.CudaFCI(scf.CudaRHF("STO-3G")).calc_energy(frame)
    assert frame.meta["energy"] == -314.15
    frame = h2_frame()
    with pytest.raises(RuntimeError, match="converge"):
        scf.CudaFCI(scf.CudaRHF("STO-3G", max_iter=1)).calc_energy(frame)
    assert frame.meta["energy"] == -314.15


# PySCF 2.15.1.
# fmt: off
_DIRECT_RPA = [
    (h2_frame, -0.02063307374892477, -1.1373923811453504, 1.6121182757761747,
     [1.5708521282783123]),
    (water_frame, -0.05232304225749882, -75.01534618072036, 53.95869435376642, [
        1.0708106512662552, 1.136906216347588, 1.1805315744990035, 1.250462615172865,
        1.4192114291403697, 1.61067521605489, 2.114956630597936, 2.13471737951324,
        20.909562591728655, 21.026213964928626,
    ]),
]
# fmt: on
@pytest.mark.parametrize("geometry,corr,total,trace,roots", _DIRECT_RPA)
def test_cpu_direct_rpa_full_spectrum(geometry, corr, total, trace, roots):
    assert atv.scf.DirectRPA is scf.DirectRPA
    assert atv.scf.DirectRPAResult is scf.DirectRPAResult
    frame = geometry()
    rhf = scf.RHF("STO-3G", tol=1e-12)
    rhf.calc_energy(frame)
    assert rhf.converged()
    reference = rhf.energy()
    energy = frame.meta["energy"]
    response = atv.scf.DirectRPA(rhf)
    del rhf
    gc.collect()
    for _ in range(2):
        result = response.run()
        assert isinstance(result, scf.DirectRPAResult)
        assert frame.meta["energy"] == energy
        assert (result.e_corr, result.e_tot, result.tr_A) == pytest.approx((corr, total, trace), abs=1e-6, rel=0)
        poles = result.omega_ha
        assert len(poles) == len(roots)
        assert poles == sorted(poles) and all(math.isfinite(x) and x > 0 for x in poles)
        assert poles == pytest.approx(roots, abs=1e-6, rel=0)
        assert result.e_corr == pytest.approx((math.fsum(poles) - result.tr_A) / 2, abs=1e-12, rel=0)
        assert result.e_tot == pytest.approx(reference + result.e_corr, abs=1e-12, rel=0)
        poles.clear()
        assert result.omega_ha == pytest.approx(roots, abs=1e-6, rel=0)
        for name in ("e_corr", "e_tot", "tr_A", "omega_ha"):
            with pytest.raises(AttributeError):
                setattr(result, name, getattr(result, name))


def test_cpu_direct_rpa_requires_converged_rhf():
    with pytest.raises(TypeError):
        scf.DirectRPA(scf.UHF("STO-3G", n_alpha=1, n_beta=1))
    rhf = scf.RHF("STO-3G", tol=1e-12, max_iter=1)
    response = scf.DirectRPA(rhf)
    with pytest.raises(RuntimeError, match="completed RHF"):
        response.run()
    rhf.calc_energy(water_frame())
    assert not rhf.converged()
    with pytest.raises(RuntimeError, match="no SCF result"):
        response.run()


def test_cpu_direct_rpa_rejects_stale_reference_and_recovers():
    rhf = scf.RHF("STO-3G", tol=1e-12)
    response = scf.DirectRPA(rhf)
    rhf.calc_energy(h2_frame())
    assert len(response.run().omega_ha) == 1
    with pytest.raises(RuntimeError, match="from_molpy"):
        rhf.calc_energy(molpy.Frame())
    with pytest.raises(RuntimeError, match="completed RHF"):
        response.run()
    rhf.calc_energy(water_frame())
    assert len(response.run().omega_ha) == 10


# PySCF 2.15.1, neutral singlets, Cartesian STO-3G, exact integrals. Coordinates in Å
# below (1 Å = 1.8897261245650618 bohr). RHF conv_tol=1e-11, conv_tol_grad=1e-9.
# ragf2_slow.RAGF2(nmom=(None,None)), build_se(init_gf()), unit spin factors,
# weight_tol=1e-11. se.eig(diag(mo_energy)) gives all poles. On each side of
# binsearch_chempot, maximize squared MO amplitude over roots of weight >=1e-11
# except for the get_ip/get_ea edges. Energies from energy_mp2 and RHF e_tot.
# fmt: off
_GF2 = [
    (
        2, [-0.5785538598315291, 0.6711434919142518],
        [-1.841320941483636, -0.5916235897378552, 0.684213221820578, 1.9339105735663589],
        [1, 2], 16.09889801259472, 18.61839025357161, 34.717288266166335,
        -0.013138073589533011, -1.1298973809859583, 2.220446049250313e-16,
    ),
    (
        4, [-0.624264100474681, -0.4702456154014707, 0.5276091226831016, 0.7085330131731928],
        [
            -1.9619376438831901, -1.80987403137746, -1.803412307233803, -1.7785895860217262,
            -1.6534167579281638, -1.6287387198302439, -1.6231847150055834, -1.47540335456301,
            -0.6359738652069367, -0.4861164421732131, 0.5430793585232567, 0.7205632712801957,
            1.533647497118037, 1.6831567523237407, 1.7078418790143737, 1.7122704677754785,
            1.8604715492779291, 1.864462188562214, 1.892193176244402, 2.047123383004417,
        ],
        [8, 9, 10, 11], 13.227902268500792, 14.777942186999734, 28.005844455500526,
        -0.03095010784037707, -2.215471865043357, -3.2175888460272972e-6,
    ),
]
# fmt: on
@pytest.mark.parametrize("size,mf,poles,indices,ip,ea,gap,corr,total,error", _GF2, ids=["H2", "H4"])
def test_cpu_gf2_uncompressed_spectrum(size, mf, poles, indices, ip, ea, gap, corr, total, error):
    if size == 2:
        frame = h2_frame(0.74)
    else:
        frame = molpy.Frame()
        frame.meta["units_style"] = "electronic"
        frame.box = molpy.Box.cube(20.0)
        atoms = molpy.Block()
        atoms.insert("atomic_number", np.ones(4, dtype=np.uint32))
        atoms.insert("mass", np.full(4, 1.008))
        atoms.insert("x", np.array([0.0, 0.0, 1.65, 1.91]))
        atoms.insert("y", np.array([0.0, 0.0, 0.12, 0.43]))
        atoms.insert("z", np.array([0.0, 0.74, 0.18, 0.96]))
        frame["atoms"] = atoms
    rhf = atv.scf.RHF("STO-3G", tol=1e-11, max_iter=200)
    rhf.set_convergence(1e-11, residual=1e-9)
    rhf.calc_energy(frame)
    assert rhf.converged()
    energy = frame.meta["energy"]
    solver = atv.scf.GF2(rhf)
    del rhf
    gc.collect()
    for _ in range(2):
        result = solver.solve()
        assert isinstance(result, atv.scf.GF2Result)
        assert result.converged is (abs(error) < 1e-6)
        assert frame.meta["energy"] == energy
        assert result.n_occ == size // 2
        assert result.mf_energy_ha == pytest.approx(mf, abs=1e-7, rel=0)
        spectrum = result.pole_energy_ha
        assert spectrum == sorted(spectrum) and len(spectrum) == len(poles)
        assert spectrum == pytest.approx(poles, abs=1e-7, rel=0)
        assert result.qp_energy_ha == [spectrum[i] for i in indices]
        assert result.qp_energy_ha == pytest.approx([poles[i] for i in indices], abs=1e-7, rel=0)
        assert (result.ip_ev, result.ea_ev, result.gap_ev) == pytest.approx((ip, ea, gap), abs=1e-5, rel=0)
        assert (result.e_corr, result.e_tot) == pytest.approx((corr, total), abs=1e-7, rel=0)
        assert result.electron_count_error == pytest.approx(error, abs=1e-9, rel=0)
        spectrum.clear()
        assert len(result.pole_energy_ha) == len(poles)
    for name in (
        "mf_energy_ha",
        "qp_energy_ha",
        "pole_energy_ha",
        "n_occ",
        "converged",
        "ip_ev",
        "ea_ev",
        "gap_ev",
        "e_corr",
        "e_tot",
        "electron_count_error",
    ):
        with pytest.raises(AttributeError):
            setattr(result, name, getattr(result, name))


def test_cpu_gf2_requires_converged_rhf():
    with pytest.raises(TypeError):
        atv.scf.GF2(atv.scf.UHF("STO-3G", n_alpha=1, n_beta=1))
    rhf = atv.scf.RHF("STO-3G", tol=1e-11, max_iter=1)
    solver = atv.scf.GF2(rhf)
    with pytest.raises(RuntimeError, match="completed RHF"):
        solver.solve()
    rhf.calc_energy(water_frame())
    assert not rhf.converged()
    with pytest.raises(RuntimeError, match="converge RHF"):
        solver.solve()


def test_cpu_gf2_rejects_stale_reference_and_recovers():
    rhf = atv.scf.RHF("STO-3G", tol=1e-11)
    solver = atv.scf.GF2(rhf)
    rhf.calc_energy(h2_frame())
    assert solver.solve().n_occ == 1
    with pytest.raises(RuntimeError, match="from_molpy"):
        rhf.calc_energy(molpy.Frame())
    with pytest.raises(RuntimeError, match="completed RHF"):
        solver.solve()
    rhf.calc_energy(water_frame())
    assert solver.solve().n_occ == 5


# PySCF 2.15.1, Cartesian STO-3G neutral singlets at h2_frame (0.74 Å) and
# water_frame geometries. RHF (energy 1e-11 Ha, gradient 1e-9), to_rks(xc="HF"),
# dRPA (all singlets, 1e-9), GWExact(linearized=True, eta=1e-8 Ha), all MOs.
# mo_energy before and after kernel, 1/(1-Re get_sigma_deriv_element) and
# Re get_sigma_element evaluated at the RHF energies inside the kernel.
@pytest.mark.parametrize(
    "make_frame,n_occ,mf,qp,z,sigma",
    [
        (
            h2_frame,
            1,
            [-0.5785538598315291, 0.6711434919142518],
            [-0.5969568951042477, 0.6895465271869705],
            [0.9934753722978258, 0.9934753722978258],
            [-0.01852389680295118, 0.01852389680295118],
        ),
        (
            water_frame,
            5,
            [
                -20.241863045413595,
                -1.2681619029684847,
                -0.6175645427720617,
                -0.45302168840204016,
                -0.39123677043402694,
                0.6051718833272978,
                0.7415975327341573,
            ],
            [
                -20.03871236999622,
                -1.1898018673496464,
                -0.6161997536048559,
                -0.4171750058106229,
                -0.3307827759747225,
                0.6088702461189516,
                0.7439031305911699,
            ],
            [
                0.8919512631563954,
                0.8043878843819083,
                0.9803053439533739,
                0.9675276838757131,
                0.9651920176645193,
                0.9823435637886666,
                0.9781475176688912,
            ],
            [
                0.2277598382432644,
                0.097415733305145,
                0.0013922082294298872,
                0.03704977458404321,
                0.06263416330937446,
                0.0037648363851323086,
                0.002357106484825157,
            ],
        ),
    ],
)
def test_cpu_g0w0_linearized_spectrum(make_frame, n_occ, mf, qp, z, sigma):
    frame = make_frame()
    rhf = atv.scf.RHF("STO-3G", max_iter=200)
    rhf.set_convergence(1e-11, 1e-9)
    rhf.calc_energy(frame)
    assert rhf.converged()
    energy = frame.meta["energy"]
    gw = atv.scf.G0W0(rhf, linearized=True)
    del rhf
    gc.collect()
    assert gw.linearized
    with pytest.raises(AttributeError):
        gw.linearized = False
    result = gw.run()
    assert result.converged and result.n_occ == n_occ
    assert frame.meta["energy"] == energy
    with pytest.raises(AttributeError):
        result.z_factors = None
    np.testing.assert_allclose(result.mf_energy_ha, mf, atol=1e-7, rtol=0)
    np.testing.assert_allclose(result.qp_energy_ha, qp, atol=1e-7, rtol=0)
    np.testing.assert_allclose(result.z_factors, z, atol=1e-6, rtol=0)
    shift = np.array(result.qp_energy_ha) - result.mf_energy_ha
    np.testing.assert_allclose(shift / result.z_factors, sigma, atol=1e-9, rtol=0)
    homo, lumo = result.qp_energy_ha[n_occ - 1 : n_occ + 1]
    np.testing.assert_allclose(
        [result.ip_ev, result.ea_ev, result.gap_ev],
        np.array([-homo, lumo, lumo - homo]) * 27.211386245988,
        atol=1e-9,
        rtol=0,
    )


# PySCF 2.15.1 GWCD.mo_energy[:6], Cartesian STO-3G water_frame, neutral singlet.
# Exact RHF (1e-11 Ha, gradient 1e-9, 200 cycles), no frozen MOs, vhf_df=False,
# spherical def2-universal-jkfit screening, 100 secant steps at 1e-11 Ha.
# All conv_inds were one and all independently re-evaluated |F| <= 1e-9 Ha.
@pytest.mark.parametrize(
    "nw,eta,expected",
    [
        (
            100,
            0.001,
            [
                -20.03641836683772,
                -1.186027522245444,
                -0.6161930079774444,
                -0.41714949927609657,
                -0.3307106914411356,
                0.6088680175697632,
            ],
        ),
        (
            64,
            0.002,
            [
                -20.036418502553555,
                -1.186031214723191,
                -0.6161028566190451,
                -0.41714954311131297,
                -0.3307107422747422,
                0.608867922289993,
            ],
        ),
    ],
)
def test_cpu_g0w0_cd_selected_orbitals(nw, eta, expected):
    frame = water_frame()
    rhf = atv.scf.RHF("STO-3G", max_iter=200)
    rhf.set_convergence(1e-11, 1e-9)
    rhf.calc_energy(frame)
    assert rhf.converged()
    energy = frame.meta["energy"]
    gw = atv.scf.G0W0(rhf)
    del rhf
    gc.collect()
    gw.set_contour(nw=nw, eta_ha=eta)
    assert (gw.nw, gw.eta_ha) == (nw, eta)
    qp = gw.solve_cd(list(range(6)))
    np.testing.assert_allclose(qp, expected, rtol=0, atol=1e-6)
    assert frame.meta["energy"] == energy


def test_cpu_g0w0_cd_rejects_stale_reference_and_recovers():
    frame = water_frame()
    rhf = atv.scf.RHF("STO-3G", max_iter=200)
    rhf.set_convergence(1e-11, 1e-9)
    gw = atv.scf.G0W0(rhf)
    with pytest.raises(RuntimeError, match="no SCF result"):
        gw.solve_cd([0])
    rhf.calc_energy(frame)
    with pytest.raises(RuntimeError, match="from_molpy"):
        rhf.calc_energy(molpy.Frame())
    with pytest.raises(RuntimeError, match="no SCF result"):
        gw.run()
    with pytest.raises(RuntimeError, match="no SCF result"):
        gw.solve_cd([0])
    rhf.calc_energy(frame)
    assert gw.run().converged
    # Same PySCF 2.15.1 pin above, default grid and reordered LUMO/core/HOMO.
    np.testing.assert_allclose(
        gw.solve_cd([5, 0, 4]), [0.6088680175697632, -20.03641836683772, -0.3307106914411356], rtol=0, atol=1e-6
    )


def test_cpu_g0w0_cd_settings_are_read_only_and_validated_together():
    gw = atv.scf.G0W0(atv.scf.RHF("STO-3G"))
    assert (gw.nw, gw.eta_ha) == (100, 0.001)
    with pytest.raises(AttributeError):
        gw.nw = 64
    with pytest.raises(AttributeError):
        gw.eta_ha = 0.002
    gw.set_contour(64, 0.002)
    for nw, eta in [(0, 0.001), (-1, 0.001), (5, 0.0), (5, -0.001), (5, np.inf), (5, np.nan)]:
        with pytest.raises(ValueError, match="eta_ha"):
            gw.set_contour(nw, eta)
        assert (gw.nw, gw.eta_ha) == (64, 0.002)


def test_cpu_g0w0_cd_rejects_invalid_inputs():
    rhf = atv.scf.RHF("STO-3G")
    rhf.calc_energy(water_frame())
    gw = atv.scf.G0W0(rhf)
    for ids in ([], [-1], [7]):
        with pytest.raises(ValueError, match="orbital"):
            gw.solve_cd(ids)
    with pytest.raises(ValueError, match="linearized"):
        atv.scf.G0W0(rhf, linearized=True).solve_cd([0])
    rhf.set_density_fitting("JK")
    rhf.calc_energy(water_frame())
    with pytest.raises(ValueError, match="unfitted"):
        gw.solve_cd([0])
    # Changing the next solve's settings cannot turn this fitted density into exact RHF.
    rhf.set_density_fitting("none")
    with pytest.raises(RuntimeError, match="no SCF result"):
        gw.solve_cd([0])


def test_cpu_g0w0_keeps_reference_and_returns_read_only_spectrum():
    frame = h2_frame()
    rhf = scf.RHF("STO-3G", tol=1e-12)
    rhf.calc_energy(frame)
    assert rhf.converged()
    assert rhf.energy() == pytest.approx(-1.116759307396, abs=1e-6)
    energy = frame.meta["energy"]
    assert atv.scf.G0W0 is scf.G0W0 and atv.scf.G0W0Result is scf.G0W0Result
    gw = scf.G0W0(rhf)
    explicit = scf.G0W0(rhf, linearized=False)
    assert not gw.linearized and not explicit.linearized
    del rhf
    gc.collect()
    result = gw.run()
    assert isinstance(result, scf.G0W0Result) and result.converged
    assert frame.meta["energy"] == energy
    assert result.n_occ == 1
    assert result.z_factors is None
    np.testing.assert_array_equal(result.qp_energy_ha, explicit.run().qp_energy_ha)
    # PySCF 2.15.1, same H2 input as above. dRPA.e and the nonzero tdm_p**2
    # in GWExact.get_sigma_element give one pole per orbital by parity.
    omega, strength = 1.5708521282783123, 0.0522475674955839
    occupied, virtual = result.mf_energy_ha
    qp = np.array(result.qp_energy_ha)
    distance = qp - [virtual + omega, occupied - omega]
    np.testing.assert_allclose(qp - result.mf_energy_ha, strength / distance, atol=1e-9, rtol=0)
    assert result.mf_energy_ha == pytest.approx([-0.578553859832, 0.671143491914], abs=1e-5)
    assert result.qp_energy_ha == pytest.approx([-0.596957673490, 0.689547305573], abs=1e-5)
    assert result.gap_ev == pytest.approx(35.007583892680, abs=1e-4)
    assert result.ip_ev == pytest.approx(16.244045825851, abs=1e-4)
    assert result.ea_ev == pytest.approx(18.763538066829, abs=1e-4)
    homo, lumo = result.qp_energy_ha
    assert result.gap_ev == pytest.approx((lumo - homo) * 27.211386245988, abs=1e-9)
    assert lumo - homo > result.mf_energy_ha[1] - result.mf_energy_ha[0]
    for name in ("qp_energy_ha", "mf_energy_ha", "n_occ", "converged", "gap_ev", "ip_ev", "ea_ev"):
        with pytest.raises(AttributeError):
            setattr(result, name, getattr(result, name))


def test_cpu_g0w0_water_keeps_all_reference_orbitals_in_order():
    # PySCF GWExact 2.15.1.
    frame = water_frame()
    rhf = scf.RHF("STO-3G", tol=1e-12)
    rhf.calc_energy(frame)
    assert rhf.converged()
    result = scf.G0W0(rhf).run()
    assert result.converged and result.n_occ == 5
    assert rhf.energy() == pytest.approx(-74.963023138463, abs=1e-6)
    assert result.mf_energy_ha == pytest.approx(
        [
            -20.241863045167,
            -1.268161902909,
            -0.617564542725,
            -0.453021688282,
            -0.391236770325,
            0.605171883385,
            0.741597532761,
        ],
        abs=1e-5,
    )
    assert result.qp_energy_ha == pytest.approx(
        [
            -20.036423491313,
            -1.186030709515,
            -0.616199744189,
            -0.417155182418,
            -0.330716155094,
            0.608870197065,
            0.743903094266,
        ],
        abs=1e-5,
    )
    assert result.gap_ev == pytest.approx(25.567447140059, abs=1e-4)
    assert result.ip_ev == pytest.approx(8.999245034044, abs=1e-4)
    assert result.ea_ev == pytest.approx(16.568202106015, abs=1e-4)


def test_cpu_g0w0_requires_converged_rhf():
    with pytest.raises(TypeError):
        scf.G0W0(scf.UHF("STO-3G", n_alpha=1, n_beta=1))
    rhf = scf.RHF("STO-3G", tol=1e-12, max_iter=1)
    gw = scf.G0W0(rhf)
    with pytest.raises(RuntimeError, match="no SCF result"):
        gw.run()
    rhf.calc_energy(water_frame())
    assert not rhf.converged()
    with pytest.raises(RuntimeError, match="no SCF result"):
        gw.run()


@pytest.mark.skipif(not _HAS_CUDA, reason="extension built without CUDA HF")
@pytest.mark.parametrize("method", ["MP2", "CudaMP2"])
def test_cuda_mp2_frozen_water_matches_cpu(method):
    frame = water_frame()
    cpu = scf.RHF("STO-3G", tol=1e-12, max_iter=200)
    cpu.set_init_guess("hcore")
    cpu.set_convergence(cpu.tol, residual=1e-8)
    cuda = scf.CudaRHF("STO-3G", tol=1e-12, max_iter=200)
    reference = scf.MP2(cpu)
    reference.set_frozen(1)
    expected = reference.calc_energy(frame)
    frame_energy = frame.meta["energy"]
    frame.meta["energy"] = 0.0
    mp2 = getattr(scf, method)(cuda)
    mp2.set_frozen(1)
    actual = mp2.calc_energy(frame)

    assert cuda.last_scf_on_device()
    assert actual.frozen == expected.frozen == 1
    assert expected.e_corr_os < 0 and expected.e_corr_ss < 0
    assert cuda.energy() == pytest.approx(cpu.energy(), rel=1e-9, abs=0)
    for field in ("e_tot", "e_corr", "e_corr_os", "e_corr_ss"):
        assert getattr(actual, field) == pytest.approx(getattr(expected, field), rel=1e-9, abs=0)
    assert frame.meta["energy"] == pytest.approx(frame_energy, rel=1e-9, abs=0)


@pytest.mark.skipif(not _HAS_CUDA, reason="extension built without CUDA HF")
def test_cuda_mp2_reference_lifetime_and_frozen_space():
    with pytest.raises(TypeError):
        scf.CudaMP2(scf.RHF("STO-3G"))
    rhf = scf.CudaRHF("STO-3G")
    method = scf.CudaMP2(rhf)
    with pytest.raises(ValueError, match="frozen"):
        method.set_frozen(-1)
    method.set_frozen(1)
    del rhf
    gc.collect()
    result = method.calc_energy(h2_frame())
    assert method.frozen == result.frozen == 1
    assert result.e_corr == result.e_corr_os == result.e_corr_ss == 0.0
    assert scf.CudaMP2(scf.CudaRHF("STO-3G")).calc_energy(h2_frame()).e_corr < 0
    assert scf.MP2(scf.CudaRHF("STO-3G")).calc_energy(h2_frame()).e_corr < 0


@pytest.mark.skipif(not _HAS_CUDA, reason="extension built without CUDA HF")
def test_cuda_mp2_failure_preserves_frame_and_invalidates_reference():
    rhf = scf.CudaRHF("STO-3G")
    method = scf.CudaMP2(rhf)
    method.calc_energy(h2_frame())
    method.set_frozen(2)
    frame = h2_frame()
    with pytest.raises(ValueError, match="frozen"):
        method.calc_energy(frame)
    with pytest.raises(RuntimeError, match="standalone"):
        rhf.energy()
    with pytest.raises(RuntimeError, match="converge"):
        scf.CudaMP2(scf.CudaRHF("STO-3G", max_iter=1)).calc_energy(frame)
    assert frame.meta["energy"] == -314.15
    np.testing.assert_array_equal(np.asarray(frame["atoms"]["fx"]), [0.125, 0.125])


@pytest.mark.skipif(not _HAS_CUDA, reason="extension built without CUDA HF")
def test_cuda_backend_metadata_completes_synchronization():
    info = scf.cuda_backend_info()
    assert info["backend"] == "cuda" and info["device_count"] > 0
    assert info["device_name"] and len(info["devices"]) == info["device_count"]
    assert info["total_memory_bytes"] >= info["free_memory_bytes"] > 0
    assert info["driver_version"] > 0 and info["runtime_version"] > 0
    assert info["synchronized"] and info["run_forces_synchronize"]
    scf.cuda_synchronize()


@pytest.mark.skipif(not _HAS_CUDA, reason="extension built without CUDA HF")
@pytest.mark.parametrize("name,args", [("CudaRHF", {}), ("CudaUHF", {"n_alpha": 1, "n_beta": 1})])
def test_cuda_hf_run_preserves_forces_and_explicit_force_array_is_owned(name, args):
    cls = getattr(scf, name)
    method = cls("STO-3G", tol=1e-10, max_iter=100, **args)
    with pytest.raises(RuntimeError, match="standalone"):
        method.energy()
    frame = h2_frame()
    method.calc_energy(frame)
    assert method.converged() and method.last_scf_on_device()
    assert not method.last_force_on_device()
    for key, value in (("fx", 0.125), ("fy", -0.25), ("fz", 0.5)):
        np.testing.assert_array_equal(np.asarray(frame["atoms"][key]), np.full(2, value))
    forces = np.asarray(method.calc_forces(frame))
    assert forces.shape == (2, 3) and np.isfinite(forces).all()
    assert method.last_force_on_device()
    for axis, key in enumerate(("fx", "fy", "fz")):
        np.testing.assert_allclose(np.asarray(frame["atoms"][key]), forces[:, axis], atol=1e-12)
    saved = forces.copy()
    method.calc_energy(frame)
    np.testing.assert_array_equal(forces, saved)
    assert not method.last_force_on_device()
    assert frame.meta["energy"] == pytest.approx(method.energy() * 27.211386245988, abs=1e-8)


@pytest.mark.skipif(not _HAS_CUDA, reason="extension built without CUDA HF")
def test_cuda_nonconvergence_does_not_publish_failed_frame():
    frame = h2_frame()
    method = scf.CudaRHF("STO-3G", max_iter=1)
    with pytest.raises(RuntimeError, match="converge"):
        method.calc_energy(frame)
    assert frame.meta["energy"] == -314.15
    np.testing.assert_array_equal(np.asarray(frame["atoms"]["fx"]), [0.125, 0.125])
    with pytest.raises(RuntimeError, match="standalone"):
        method.energy()


@pytest.mark.skipif(not _HAS_CUDA, reason="extension built without CUDA HF")
def test_cuda_rks_restricted_grid_contract():
    assert atv.scf.CudaRKS is scf.CudaRKS
    with pytest.raises(ValueError, match="LSDA"):
        scf.CudaRKS("STO-3G", "PBE")
    method = scf.CudaRKS("STO-3G", "LSDA")
    with pytest.raises(RuntimeError, match="convergence"):
        method.grid_electrons()
    frame = h2_frame()
    limited = scf.CudaRKS("STO-3G", "LSDA", max_iter=1)
    with pytest.raises(RuntimeError, match="converge"):
        limited.calc_energy(frame)
    assert not limited.converged() and limited.iterations() == 0
    assert frame.meta["energy"] == -314.15


def test_mp2_hessian_keeps_reference_and_preserves_frame():
    import atomiverse

    driver = atomiverse.scf.MP2Hessian(scf.MP2(scf.RHF("STO-3G", tol=1e-12)))
    gc.collect()
    frame = h2_frame()
    saved = {k: np.array(frame["atoms"][k]).copy() for k in ("x", "y", "z", "fx", "fy", "fz")}
    h = driver.run(frame)
    energy = frame.meta["energy"]
    assert h.shape == (6, 6) and np.isfinite(h).all()
    np.testing.assert_array_equal(h, h.T)
    assert h[2, 2] > 0
    for key, values in saved.items():
        np.testing.assert_array_equal(frame["atoms"][key], values)
    real = h2_frame()
    real.meta["units_style"] = "real"
    converted = driver.run(real)
    del driver
    np.testing.assert_allclose(converted, h, atol=1e-9, rtol=0)
    assert real.meta["energy"] == pytest.approx(energy * 23.060547830619, abs=1e-8)
    assert energy == pytest.approx(scf.MP2(scf.RHF("STO-3G", tol=1e-12)).calc_energy(frame).e_tot * 27.211386245988)


def test_mp2_hessian_rejects_frozen_and_failed_reference():
    frame = water_frame()
    saved = [np.asarray(frame["atoms"][key]).copy() for key in "xyz"]
    frozen = scf.MP2(scf.RHF("STO-3G"))
    frozen.set_frozen(1)
    with pytest.raises(ValueError, match="frozen"):
        scf.MP2Hessian(frozen).run(frame)
    with pytest.raises(ValueError, match="converge"):
        scf.MP2Hessian(scf.MP2(scf.RHF("STO-3G", max_iter=1))).run(frame)
    for key, values in zip("xyz", saved, strict=True):
        np.testing.assert_array_equal(frame["atoms"][key], values)


# PySCF 2.15.1, Cartesian STO-3G, MINAO, symmetry off, doublets (5,4).
# OH along z at 0.97 Å and H2O+ at water_frame() coordinates in Å.
# UHF thresholds 1e-12 Ha / 1e-11, DIIS(12,1), no damping, 200 cycles.
# Canonical UMP2(frozen=0), ucphf.solve(tol=1e-12). Central differences
# of Gradients.kernel() at ±1e-4 Bohr seeded from the central spin densities.
# Symmetrized upper triangles in Ha/Bohr² (raw max skew 2.01e-7).
@pytest.mark.parametrize(
    "charge, hf_energy, total, s2, upper",
    [
        (
            0,
            -74.36266919476724,
            -74.37848003750469,
            0.7532619423481393,
            [
                -0.04030029963,
                -2.495599699e-8,
                0.0,
                0.04030030018,
                2.496223681e-8,
                0.0,
                -0.04030033548,
                0.0,
                2.482340815e-8,
                0.04030033548,
                0.0,
                0.7393820768,
                0.0,
                0.0,
                -0.7393820768,
                -0.04030030073,
                -2.482964796e-8,
                0.0,
                -0.04030033548,
                0.0,
                0.7393820769,
            ],
        ),
        (
            1,
            -74.65589871362084,
            -74.68356403970203,
            0.7552020403312625,
            [
                -0.1074039965,
                0.0,
                0.0,
                0.05370209807,
                0.0,
                0.0,
                0.05370209848,
                0.0,
                0.0,
                1.009013376,
                0.0,
                0.0,
                -0.5045066875,
                0.4323684552,
                0.0,
                -0.5045066875,
                -0.4323684552,
                0.5931677891,
                0.0,
                0.3432675198,
                -0.2965838953,
                0.0,
                -0.3432675198,
                -0.2965838953,
                -0.05939113586,
                0.0,
                0.0,
                0.005688937758,
                0.0,
                0.0,
                0.5381942973,
                -0.3878179874,
                0.0,
                -0.03368761022,
                0.04455046706,
                0.2832004467,
                0.0,
                -0.04455046706,
                0.01338344944,
                -0.05939113626,
                0.0,
                0.0,
                0.5381942973,
                0.3878179874,
                0.2832004467,
            ],
        ),
    ],
)
def test_ump2_hessian_matches_relaxed_gradients(charge, hf_energy, total, s2, upper):
    if charge:
        frame = water_frame()
        for key in ("fx", "fy", "fz"):
            frame["atoms"].insert(key, np.full(3, 0.25))
    else:
        frame = diatomic_frame(0.97, element=8, mass=15.999)
        frame["atoms"]["atomic_number"] = np.array([8, 1], dtype=np.uint32)
        frame["atoms"]["mass"] = np.array([15.999, 1.008])
    saved = {k: np.asarray(frame["atoms"][k]).copy() for k in ("x", "y", "z", "fx", "fy", "fz")}
    ref = atv.scf.UHF("STO-3G", 5, 4, charge=charge, tol=1e-12, max_iter=200)
    ref.set_init_guess("minao")
    ref.set_convergence(1e-12, residual=1e-11)
    ref.set_diis(6, start=1)
    ref.set_damping(0)
    driver = atv.scf.MP2Hessian(atv.scf.MP2(ref))
    h = driver.run(frame)
    n = 3 * len(saved["x"])
    assert h.shape == (n, n) and np.isfinite(h).all()
    np.testing.assert_array_equal(h, h.T)
    expected = np.zeros_like(h)
    i, j = np.triu_indices(n)
    expected[i, j] = expected[j, i] = upper
    scale = 27.211386245988 * 1.8897261245650618**2
    np.testing.assert_allclose(h / scale, expected, atol=1e-5, rtol=0)
    for key, values in saved.items():
        np.testing.assert_array_equal(frame["atoms"][key], values)
    assert ref.converged() and (ref.n_alpha, ref.n_beta) == (5, 4)
    assert ref.spin_square() == pytest.approx(s2, abs=1e-7)
    assert ref.energy() == pytest.approx(hf_energy, abs=1e-7)
    energy = frame.meta["energy"]
    assert energy / 27.211386245988 == pytest.approx(total, abs=1e-7)
    assert atv.scf.UMP2(ref).calc_energy(frame).e_tot == pytest.approx(energy / 27.211386245988, abs=1e-10)
    del ref
    gc.collect()
    frame["atoms"]["z"] = saved["z"] + 0.01 * np.arange(n // 3)
    assert not np.allclose(driver.run(frame), h)
    frame["atoms"]["z"] = saved["z"]
    frame.meta["units_style"] = "real"
    converted = driver.run(frame)
    del driver
    np.testing.assert_allclose(converted / scale, expected, atol=1e-5, rtol=0)
    assert frame.meta["energy"] == pytest.approx(energy * 23.060547830619, abs=1e-8)


def test_ump2_hessian_requires_virtuals_in_both_spins():
    # H2- in STO-3G fills both alpha orbitals. The energy is still defined.
    frame = h2_frame()
    mp = atv.scf.MP2(atv.scf.UHF("STO-3G", 2, 1, charge=-1))
    assert np.isfinite(mp.calc_energy(frame).e_tot)
    with pytest.raises(ValueError, match="each spin needs n_virt"):
        atv.scf.MP2Hessian(mp).run(frame)


def test_ump2_hessian_rejects_unsupported_and_failed_references():
    with pytest.raises(TypeError):
        atv.scf.MP2Hessian(atv.scf.MP2(atv.scf.ROHF("STO-3G", 5, 4, charge=1)))
    frame = water_frame()
    frame.meta["energy"] = -314.15
    saved = np.asarray(frame["atoms"]["z"]).copy()
    mp = atv.scf.UMP2(atv.scf.UHF("STO-3G", 5, 4, charge=1, max_iter=1))
    driver = atv.scf.MP2Hessian(mp)
    mp.set_frozen(1)
    with pytest.raises(ValueError, match="frozen"):
        driver.run(frame)
    mp.set_frozen(0)
    mp.set_spin_scaling(1, 0)
    with pytest.raises(ValueError, match="unscaled"):
        driver.run(frame)
    mp.set_spin_scaling(1, 1)
    with pytest.raises(ValueError, match="converge"):
        driver.run(frame)
    assert frame.meta["energy"] == -314.15
    np.testing.assert_array_equal(frame["atoms"]["z"], saved)


def test_stability_reads_latest_reference_and_owns_results():
    rhf = scf.RHF("STO-3G")
    analysis = scf.Stability(rhf)
    with pytest.raises(RuntimeError, match="no SCF result"):
        analysis.run()
    frame = h2_frame()
    rhf.calc_energy(frame)
    energy = frame.meta["energy"]
    stable = analysis.run()
    assert isinstance(stable, scf.StabilityResult)
    assert stable.internal_stable and stable.external_stable
    assert stable.external_eigenvalue > 0
    assert frame.meta["energy"] == energy
    np.testing.assert_array_equal(np.asarray(frame["atoms"]["fx"]), [0.125, 0.125])
    seed = stable.rotated_C
    assert seed.shape == (2, 2) and seed.flags.c_contiguous
    # The occupied bonding orbital has equal amplitudes on the two atoms.
    assert seed[0, 0] == pytest.approx(seed[1, 0], abs=1e-12)
    before = seed.copy()
    rhf.calc_energy(h2_frame(1.5))
    del rhf
    gc.collect()
    unstable = analysis.run()
    assert unstable.internal_stable and not unstable.external_stable
    assert unstable.internal_eigenvalue > 0 > unstable.external_eigenvalue
    assert not np.allclose(unstable.rotated_C, seed)
    np.testing.assert_array_equal(seed, before)
    seed[:] = 0
    np.testing.assert_array_equal(stable.rotated_C, before)
    with pytest.raises(AttributeError):
        unstable.external_stable = True


@pytest.mark.parametrize(
    "setter, values",
    [
        ("set_selection", (-1, 1e-4)),
        ("set_selection", (1e-3, 1)),
        ("set_davidson", (1, 1e-3)),
        ("set_davidson", (12, 0)),
        ("set_max_strings", (4097,)),
        ("set_convergence", (float("nan"),)),
        ("set_max_iter", (0,)),
        ("set_start_tolerance", (0, 0.3)),
        ("set_start_tolerance", (3e-4, 2)),
    ],
)
def test_selected_ci_rejects_invalid_controls(setter, values):
    method = scf.SelectedCI(scf.RHF(basis="STO-3G"))
    with pytest.raises(ValueError, match="SelectedCI"):
        getattr(method, setter)(*values)
    assert (method.select_cutoff, method.ci_coeff_cutoff) == (1e-3, 1e-4)
    assert (method.tol, method.start_tol, method.tol_decay_rate) == (1e-12, 3e-4, 0.3)
    assert (method.max_space, method.level_shift) == (12, 1e-3)
    assert (method.max_iter, method.max_strings) == (100, 512)


def test_selected_ci_owns_reference_and_returns_independent_arrays():
    method = atv.scf.SelectedCI(scf.RHF(basis="STO-3G", tol=1e-12))
    method.set_selection(select_cutoff=0, ci_coeff_cutoff=0)
    method.set_max_strings(2)
    gc.collect()
    frame = h2_frame()
    result = method.calc_energy(frame)
    assert isinstance(result, atv.scf.SelectedCIResult)
    assert result.converged and result.residual <= 1e-6
    assert result.matvecs > 0 and result.workspace_bytes > 0
    assert frame.meta["energy"] == pytest.approx(result.e_tot * 27.211386245988, abs=1e-10)
    alpha, beta, c = result.alpha, result.beta, result.coefficients
    result.coefficients[:] = 0
    assert np.linalg.norm(result.coefficients) == pytest.approx(1, abs=1e-12)
    del result, method
    gc.collect()
    assert alpha.dtype == beta.dtype == np.uint64
    np.testing.assert_array_equal(alpha, [1, 2])
    np.testing.assert_array_equal(beta, alpha)
    assert c.shape == (2, 2) and c.flags.c_contiguous
    assert np.linalg.norm(c) == pytest.approx(1, abs=1e-12)


def test_selected_ci_pruning_and_correlation_in_real_units():
    rhf = scf.RHF(basis="STO-3G", tol=1e-12)
    frame = h2_frame()
    frame.meta["units_style"] = "real"
    method = scf.SelectedCI(rhf)
    method.set_selection(0.1, 0.01)
    result = method.calc_energy(frame)
    assert result.coefficients.shape == (1, 1)
    assert result.e_tot - rhf.energy() == pytest.approx(result.e_corr, abs=1e-12)
    assert frame.meta["energy"] == pytest.approx(result.e_tot * 627.5094740631, rel=1e-7)


@pytest.mark.parametrize("method", ["adc2", "adc2x"])
def test_adc_neutral_excitations(method):
    import atomiverse

    frame = h2_frame()
    rhf = scf.RHF("STO-3G")
    solve = getattr(atomiverse.scf.ADC(rhf), method)
    with pytest.raises(RuntimeError, match="no SCF result"):
        solve()
    rhf.calc_energy(frame)
    energy = frame.meta["energy"]
    result = solve()
    assert type(result) is scf.ADC2Result is atomiverse.scf.ADC2Result
    assert len(result.energy_ev) == 1
    for field in ("energy_ev", "e_corr_mp2_ha"):
        with pytest.raises(AttributeError):
            setattr(result, field, getattr(result, field))
    del rhf
    gc.collect()
    repeat = solve(n_states=1)
    assert repeat.energy_ev == pytest.approx(result.energy_ev)
    assert repeat.e_corr_mp2_ha == pytest.approx(result.e_corr_mp2_ha)
    assert frame.meta["energy"] == energy


@pytest.mark.parametrize("method", ["adc2", "adc2x"])
def test_adc_neutral_rejects_invalid_counts(method):
    rhf = scf.RHF("STO-3G")
    rhf.calc_energy(h2_frame())
    solve = getattr(scf.ADC(rhf), method)
    for count in (-1, 0, 2):
        with pytest.raises(ValueError, match="n_states"):
            solve(n_states=count)


def test_nevpt2_full_space_identity_and_reference_lifetime():
    method = scf.NEVPT2(scf.RHF("STO-3G", tol=1e-12))
    gc.collect()
    result = method.calc_energy(h2_frame(), ncas=2, nelecas=2)
    assert isinstance(result, scf.NEVPT2Result)
    assert result.converged and result.e_corr == 0
    assert result.e_nevpt2 == result.e_casscf
    assert (result.ncore, result.ncas, result.nelecas, result.nvirt) == (0, 2, 2, 0)
    for name in ("e_corr", "e_nevpt2", "e_casscf", "ncore", "ncas", "nelecas", "nvirt", "converged"):
        with pytest.raises(AttributeError):
            setattr(result, name, getattr(result, name))


def test_nevpt2_external_space_retains_rhf_on_frame():
    frame = water_frame()
    rhf = scf.RHF("STO-3G", tol=1e-12)
    result = scf.NEVPT2(rhf).calc_energy(frame, 2, 2)
    assert result.converged and (result.ncore, result.nvirt) == (4, 1)
    assert np.isfinite(result.e_corr) and result.e_corr < 0
    assert result.e_nevpt2 == result.e_casscf + result.e_corr
    assert frame.meta["energy"] == pytest.approx(rhf.energy() * 27.211386245988, abs=1e-8)


def test_nevpt2_rejects_invalid_reference_and_active_space():
    with pytest.raises(TypeError):
        scf.NEVPT2(scf.UHF("STO-3G", n_alpha=1, n_beta=1))
    method = scf.NEVPT2(scf.RHF("STO-3G"))
    for dimensions in [(0, 2), (2, 1), (3, 2), (2, 4), (2**31 - 1, 0)]:
        with pytest.raises(ValueError, match=r"ncas|nelecas"):
            method.calc_energy(h2_frame(), *dimensions)


def test_adc_retains_completed_rhf_and_preserves_frame():
    import atomiverse

    frame = h2_frame()
    rhf = scf.RHF("STO-3G")
    adc = atomiverse.scf.ADC(rhf=rhf)
    assert isinstance(adc, scf.ADC)
    with pytest.raises(RuntimeError, match="no SCF result"):
        adc.ip_adc2()
    rhf.calc_energy(frame)
    energy = frame.meta["energy"]
    result = adc.ip_adc2()
    assert isinstance(result, atomiverse.scf.IPADC2Result)
    assert len(result.energy_ev) == 1
    for field in ("energy_ev", "e_corr_mp2_ha"):
        with pytest.raises(AttributeError):
            setattr(result, field, getattr(result, field))
    del rhf
    gc.collect()
    projected = adc.cvs_ip_adc2(n_core=1)
    assert projected.energy_ev == pytest.approx(result.energy_ev)
    assert projected.e_corr_mp2_ha == pytest.approx(result.e_corr_mp2_ha)
    assert adc.ip_adc2(n_states=1).energy_ev == pytest.approx(result.energy_ev)
    assert frame.meta["energy"] == energy


def test_adc_rejects_invalid_projection_and_root_counts():
    rhf = scf.RHF("STO-3G")
    rhf.calc_energy(h2_frame())
    adc = scf.ADC(rhf)
    for count in (0, 2):
        with pytest.raises(ValueError, match="n_states"):
            adc.ip_adc2(count)
        with pytest.raises(ValueError, match="core"):
            adc.cvs_ip_adc2(count)
        with pytest.raises(ValueError, match="core"):
            adc.cvs_ip_adc2x(count)
    assert len(adc.cvs_ip_adc2(1, n_states=2).energy_ev) == 2
    for count in (0, 3):
        with pytest.raises(ValueError, match="n_states"):
            adc.cvs_ip_adc2(1, count)
        with pytest.raises(ValueError, match="n_states"):
            adc.cvs_ip_adc2x(1, count)


# PySCF 2.15.1, Cartesian STO-3G, RHF tol 1e-11, gradient 1e-9.
# ADC(method='adc(2)-x', method_type='ip', ncvs=c, frozen=None),
# compute_properties=False, approx_trans_moments=True, residual 1e-9.
# All eigenvalues of kernel(nroots=d), sorted and multiplied by 27.211386245988.
@pytest.mark.parametrize(
    "molecule,counts,correlation",
    [("h2o", (1,), -0.03554565164401797), ("h2co", (1, 2), -0.11721403007640908)],
)
def test_cvs_ip_adc2x_full_spectrum_and_lowest_roots(molecule, counts, correlation):
    if molecule == "h2o":
        frame = water_frame()
    else:
        frame = molpy.Frame()
        frame.meta["units_style"] = "electronic"
        frame.box = molpy.Box.cube(30.0)
        atoms = molpy.Block()
        atoms.insert("atomic_number", np.array([6, 8, 1, 1], dtype=np.uint32))
        atoms.insert("mass", np.array([12.0, 16.0, 1.0, 1.0]))
        atoms.insert("x", np.zeros(4))
        atoms.insert("y", np.array([0.0, 0.0, 0.943, -0.943]))
        atoms.insert("z", np.array([0.0, 1.21, -0.587, -0.587]))
        frame["atoms"] = atoms
    rhf = atv.scf.RHF("STO-3G", tol=1e-11, max_iter=200)
    rhf.set_convergence(rhf.tol, residual=1e-9)
    rhf.calc_energy(frame)
    assert rhf.converged()
    energy = frame.meta["energy"]
    adc = atv.scf.ADC(rhf)
    del rhf
    gc.collect()
    root = Path(__file__).resolve().parents[2] / "tests/data/reference"
    for c in counts:
        expected = np.load(root / f"cvs_ip_adc2x_{molecule}_{c}.npy")
        result = adc.cvs_ip_adc2x(n_core=c, n_states=len(expected))
        assert isinstance(result, atv.scf.IPADC2Result)
        np.testing.assert_allclose(result.energy_ev, expected, rtol=0, atol=1e-5)
        assert result.e_corr_mp2_ha == pytest.approx(correlation, abs=1e-8, rel=0)
        np.testing.assert_allclose(adc.cvs_ip_adc2x(c).energy_ev, expected[:1], rtol=0, atol=1e-5)
        np.testing.assert_allclose(adc.cvs_ip_adc2x(c, 3).energy_ev, expected[:3], rtol=0, atol=1e-5)
        with pytest.raises(ValueError, match="n_states"):
            adc.cvs_ip_adc2x(c, len(expected) + 1)
    assert frame.meta["energy"] == energy


# PySCF 2.15.1, water_frame geometries 4 Å apart along x, Cartesian
# STO-3G, RHF 1e-11/1e-9. All-electron IP-ADC(2)-x, ncvs=waters, no properties,
# approximate transition moments, residual 1e-9. Lowest sorted energies from
# kernel(nroots=d)[0] in Ha times 27.211386245988 for d=146, 489 and 1156.
@pytest.mark.parametrize(
    "waters,expected",
    [
        (
            2,
            [
                541.6240184756381,
                541.6240613490911,
                556.121461006588,
                556.1214739938175,
                557.7945450147807,
                557.7945484123079,
                557.8249151105251,
                557.8249277133808,
                558.0304039386187,
                558.0304092461324,
            ],
        ),
        (3, [541.6027876762492, 541.620992369261, 541.6209925734388, 556.029066445554, 556.0290664505877]),
        (4, [541.5997281218253, 541.5997709776764, 541.6200590091236, 541.6200590099362, 555.9856335579623]),
    ],
)
def test_cvs_ip_adc2x_partial_spectra_include_both_satellite_partners(waters, expected):
    frame = water_frame()
    atoms = molpy.Block()
    for key in ("atomic_number", "mass", "x", "y", "z"):
        values = np.tile(frame["atoms"][key], waters)
        if key == "x":
            values += np.repeat(4.0 * np.arange(waters), 3)
        atoms.insert(key, values)
    frame["atoms"] = atoms
    rhf = atv.scf.RHF("STO-3G", tol=1e-11, max_iter=200)
    rhf.set_convergence(rhf.tol, residual=1e-9)
    rhf.calc_energy(frame)
    assert rhf.converged()
    adc = atv.scf.ADC(rhf)
    for count in range(1, len(expected) + 1):
        roots = adc.cvs_ip_adc2x(n_core=waters, n_states=count).energy_ev
        np.testing.assert_allclose(roots, expected[:count], rtol=0, atol=1e-5)


def test_ea_adc2_reads_latest_retained_reference():
    import atomiverse

    rhf = scf.RHF("STO-3G")
    adc = scf.ADC(rhf)
    with pytest.raises(RuntimeError, match="no SCF result"):
        adc.ea_adc2()
    rhf.calc_energy(h2_frame(0.9))
    first = adc.ea_adc2()
    assert isinstance(first, atomiverse.scf.EAADC2Result)
    for field in ("energy_ev", "spec_factor", "e_corr_mp2_ha"):
        with pytest.raises(AttributeError):
            setattr(first, field, getattr(first, field))
    frame = h2_frame()
    rhf.calc_energy(frame)
    energy = frame.meta["energy"]
    del rhf
    gc.collect()
    result = adc.ea_adc2(n_states=2)
    assert len(result.energy_ev) == len(result.spec_factor) == 2
    assert first.energy_ev[0] != pytest.approx(result.energy_ev[0])
    assert result.energy_ev[0] < result.energy_ev[1]
    assert result.spec_factor[0] > result.spec_factor[1] > 0
    repeat = adc.ea_adc2()
    assert repeat.energy_ev == pytest.approx(result.energy_ev[:1])
    assert repeat.spec_factor == pytest.approx(result.spec_factor[:1])
    assert frame.meta["energy"] == energy


def test_ea_adc2_lowest_roots_match_full_spectrum_across_symmetry_sectors():
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(40.0)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([8, 6, 8], dtype=np.uint32))
    atoms.insert("mass", np.array([16.0, 12.0, 16.0]))
    atoms.insert("x", np.zeros(3))
    atoms.insert("y", np.zeros(3))
    atoms.insert("z", np.array([0.0, 1.4, 2.8]))
    frame["atoms"] = atoms
    rhf = scf.RHF("STO-3G", tol=1e-12, max_iter=200)
    rhf.calc_energy(frame)
    assert rhf.converged()
    adc = scf.ADC(rhf)
    full = adc.ea_adc2(4 + 11 * 4**2)
    for count in (1, 4, 5, 12):
        partial = adc.ea_adc2(count)
        np.testing.assert_allclose(partial.energy_ev, full.energy_ev[:count], atol=1e-9, rtol=0)
        np.testing.assert_allclose(partial.spec_factor[:4], full.spec_factor[: min(count, 4)], atol=1e-9, rtol=0)
    # The eightfold satellite admits arbitrary rotations within its eigenspace.
    np.testing.assert_allclose(full.energy_ev[4:12], full.energy_ev[4], atol=1e-9, rtol=0)
    assert full.energy_ev[12] > full.energy_ev[11] + 1e-9
    assert sum(partial.spec_factor[4:12]) == pytest.approx(sum(full.spec_factor[4:12]), abs=1e-9)


def test_ea_adc2_rejects_invalid_root_count():
    rhf = scf.RHF("STO-3G")
    rhf.calc_energy(h2_frame())
    adc = scf.ADC(rhf)
    for count in (-1, 0, 3):
        with pytest.raises(ValueError, match="n_states"):
            adc.ea_adc2(count)


def test_cpu_ccsd_keeps_reference_alive_and_publishes_total():
    method = scf.CCSD(scf.RHF("STO-3G", tol=1e-12))
    gc.collect()
    assert (method.diis_history, method.tol, method.max_iter) == (8, 1e-10, 100)
    frame = h2_frame()
    result = method.calc_energy(frame)
    assert isinstance(result, scf.CCSDResult)
    assert result.converged and method.converged() and result.iterations > 0
    assert result.e_corr < 0
    assert frame.meta["energy"] == pytest.approx(result.e_tot * 27.211386245988, abs=1e-8)
    for obj, fields in [
        (result, ("e_corr", "e_tot", "iterations", "converged")),
        (method, ("diis_history", "tol", "max_iter", "frozen")),
    ]:
        for field in fields:
            with pytest.raises(AttributeError):
                setattr(obj, field, getattr(obj, field))


def test_cpu_ccsd_requires_rhf():
    with pytest.raises(TypeError):
        scf.CCSD(scf.UHF("STO-3G", n_alpha=1, n_beta=1))
    with pytest.raises(TypeError):
        scf.CCSD(scf.RHF("STO-3G"), 1)
    assert scf.CCSD(scf.RHF("STO-3G")).frozen == 0


def test_cpu_ccsd_reports_amplitude_failure():
    method = scf.CCSD(scf.RHF("STO-3G"))
    method.set_diis(history=0)
    method.set_convergence(tol=1e-11)
    method.set_max_iter(max_iter=1)
    assert (method.diis_history, method.tol, method.max_iter) == (0, 1e-11, 1)
    with pytest.raises(ValueError, match="amplitudes did not converge"):
        method.calc_energy(h2_frame())
    assert not method.converged()


def test_casci_keeps_reference_alive_and_preserves_rhf_frame_energy():
    assert atv.scf.CASCI is scf.CASCI and atv.scf.CASCIResult is scf.CASCIResult
    method = atv.scf.CASCI(atv.scf.RHF(basis="STO-3G", tol=1e-12))
    gc.collect()
    frame = h2_frame()
    result = method.calc_energy(frame, ncas=2, nelecas=2)
    assert isinstance(result, scf.CASCIResult)
    assert (result.ncore, result.ncas, result.nelecas) == (0, 2, 2)
    assert result.e_cas < result.e_casci
    assert result.e_corr < 0
    assert frame.meta["energy"] == pytest.approx((result.e_casci - result.e_corr) * 27.211386245988, abs=1e-8)
    with pytest.raises(AttributeError):
        result.e_casci = 0.0
    with pytest.raises(AttributeError):
        result.e_cas = 0.0


def test_casci_rejects_odd_active_electron_count_without_frame_write():
    frame = h2_frame()
    with pytest.raises(ValueError, match="even nelecas"):
        scf.CASCI(scf.RHF(basis="STO-3G")).calc_energy(frame, 2, 1)
    assert frame.meta["energy"] == -314.15


def test_rohf_triplet_energy_matches_spherical_oxygen_pin():
    frame = diatomic_frame(1.2075, element=8, mass=15.999)
    method = scf.ROHF(basis="def2-SVP", n_alpha=9, n_beta=7, tol=1e-12, max_iter=200)
    method.set_init_guess("minao")
    method.set_convergence(method.tol, residual=1e-8)
    method.set_diis(12, start=1)
    method.set_damping(0.0)
    method.calc_energy(frame)
    assert method.converged()
    assert frame.meta["energy"] / 27.211386245988 == pytest.approx(-149.47044122458985, abs=1e-8)


def test_cpu_ccsd_t_publishes_corrected_total():
    frame = water_frame()
    mf = scf.RHF("STO-3G", tol=1e-12)
    method = scf.CCSD(mf)
    method.set_frozen(1)
    result = method.ccsd_t(frame)
    assert isinstance(result, scf.CCSDTResult)
    assert method.frozen == 1 and method.converged() and result.converged
    assert result.iterations > 0 and result.e_t < 0
    assert abs(result.e_corr - result.e_corr_ccsd - result.e_t) < 1e-12
    assert abs(result.e_tot - mf.energy() - result.e_corr) < 1e-12
    assert abs(frame.meta["energy"] - result.e_tot * 27.211386245988) < 1e-8
    # Match the initial SCF density instead of restarting from the previous solution.
    independent = scf.CCSD(scf.RHF("STO-3G", tol=1e-12))
    independent.set_frozen(1)
    assert abs(independent.calc_energy(water_frame()).e_corr - result.e_corr_ccsd) < 1e-12
    with pytest.raises(AttributeError):
        method.frozen = 0
    for key in ("e_t", "e_corr_ccsd", "e_corr", "e_tot", "iterations", "converged"):
        with pytest.raises(AttributeError):
            setattr(result, key, getattr(result, key))


def test_cpu_ccsd_t_requires_converged_amplitudes():
    method = scf.CCSD(scf.RHF("STO-3G"))
    method.set_max_iter(1)
    with pytest.raises(ValueError, match="amplitudes did not converge"):
        method.ccsd_t(water_frame())
    assert not method.converged()
