"""Public HF binding contracts; tiny frames exercise bridges, not new oracles."""
from __future__ import annotations

import gc
import math
from functools import partial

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


@pytest.mark.parametrize("name,args", [("RHF", {}), ("UHF", {"n_alpha": 1, "n_beta": 1}),
                                      ("ROHF", {"n_alpha": 1, "n_beta": 1}),
                                      ("GHF", {"n_electrons": 2})])
def test_cpu_hf_public_methods_and_energy_only_frame_roundtrip(name, args):
    import atomiverse as av

    cls = getattr(scf, name)
    assert getattr(av, name) is cls
    assert name in scf.__all__ and name in av.__all__
    method = cls(basis="STO-3G", tol=1e-10, max_iter=200, **args)
    method.init_guess = "hcore"
    assert not hasattr(method, "integral_mode")
    assert method.max_memory_mb == 4000.0 and method.mpi is False
    method.max_memory_mb = 4000.0
    method.set_threads(1)
    method.damping = 0.0
    method.conv_tol_grad = 1e-6
    method.diis_space = 8
    method.diis_start_cycle = 1
    assert method.basis == "STO-3G" and method.tol == 1e-10
    assert method.max_iter == 200 and method.charge == 0
    assert method.damping == 0.0 and method.diis_space == 8
    assert method.diis_start_cycle == 1 and method.conv_tol_grad == 1e-6
    with pytest.raises(ValueError, match="max_memory_mb"):
        method.max_memory_mb = -1
    with pytest.raises(ValueError, match="init_guess"):
        method.init_guess = "guess"
    frame = h2_frame()
    method.run(frame)
    assert method.converged() and method.iterations() > 0
    assert frame.meta["energy"] == pytest.approx(method.energy() * 27.211386245988, abs=1e-8)
    for key, value in (("fx", 0.125), ("fy", -0.25), ("fz", 0.5)):
        np.testing.assert_array_equal(np.asarray(frame["atoms"][key]), np.full(2, value))
    if name == "ROHF":
        assert method.n_alpha == method.n_beta == 1
    if name == "GHF":
        assert method.n_electrons == 2 and method.spin_rotation == 0.2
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
    method.run(frame)
    assert method.converged() and method.iterations() > 0
    energy = method.energy()
    assert frame.meta["energy"] == pytest.approx(energy * 27.211386245988, abs=1e-8)
    forces = np.asarray(method.forces(frame))
    assert method.converged() and method.energy() == pytest.approx(energy, abs=1e-10)
    assert frame.meta["energy"] == pytest.approx(energy * 27.211386245988, abs=1e-8)
    assert forces.shape == (2, 3) and forces[0, 2] > 0
    for axis, key in enumerate(("fx", "fy", "fz")):
        np.testing.assert_array_equal(frame["atoms"][key], forces[:, axis])
    ordinary = scf.RHF("STO-3G", tol=1e-12)
    ordinary.run(frame)
    assert energy < ordinary.energy() - 1e-5


def test_rhf_x2c_rejects_iodine_ecp_before_frame_writeback():
    frame = diatomic_frame(2.67, element=53, mass=126.90447)
    keys = ("x", "y", "z", "atomic_number", "mass", "fx", "fy", "fz")
    before = {key: np.array(frame["atoms"][key], copy=True) for key in keys}
    with pytest.raises(RuntimeError, match=r"x2c.*I \(Z=53\)"):
        scf.RHF("def2-TZVPPD", x2c=True).run(frame)
    assert frame.meta["energy"] == -314.15
    for key, values in before.items():
        np.testing.assert_array_equal(frame["atoms"][key], values)


def test_ghf_forces_publish_energy_forces_and_spin_density():
    frame = h2_frame(0.90)
    method = scf.GHF("STO-3G", n_electrons=2, spin_rotation=0.0)
    forces = np.asarray(method.forces(frame))
    assert method.converged() and method.iterations() > 0
    assert np.isfinite(method.energy()) and np.isfinite(forces).all()
    assert frame.meta["energy"] == pytest.approx(method.energy() * 27.211386245988, abs=1e-8)
    columns = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
    np.testing.assert_allclose(forces, columns, atol=1e-8, rtol=0)
    ab = np.asarray(method.spin_density_block("alpha", "beta"))
    ba = np.asarray(method.spin_density_block("beta", "alpha"))
    np.testing.assert_allclose(ab, ba.T, atol=1e-14)
    np.testing.assert_allclose(ab, 0, atol=1e-14)


def test_ghf_density_requires_converged_result():
    method = scf.GHF("STO-3G", n_electrons=2, spin_rotation=0.0)
    assert method.spin_rotation == 0.0
    with pytest.raises(RuntimeError, match="converged"):
        method.spin_density_block()


def test_rhf_fit_selectors_reject_unknown_names():
    rhf = scf.RHF("def2-SVP")
    assert rhf.ri == "none"
    assert rhf.aux_basis == "def2-universal-jkfit"
    with pytest.raises(ValueError, match="ri must"):
        rhf.ri = "K"
    with pytest.raises(ValueError, match="aux_basis"):
        rhf.aux_basis = "def2-SVP"


def test_mp2_rebuilds_reference_fit_for_each_run():
    rhf = scf.RHF("def2-SVP", tol=1e-12)
    rhf.set_threads(1)
    rhf.conv_tol_grad = 1e-11
    rhf.aux_basis = "def2-universal-jkfit"
    mp = scf.MP2(rhf)
    for mode, distance in (("JK", 0.74), ("JK", 0.82), ("J", 0.82), ("none", 0.82)):
        rhf.ri = mode
        frame = h2_frame(distance)
        result = mp.run(frame)
        fresh = scf.RHF("def2-SVP", tol=1e-12)
        fresh.conv_tol_grad = rhf.conv_tol_grad
        fresh.set_threads(1)
        fresh.ri = mode
        assert result.e_tot == pytest.approx(scf.MP2(fresh).run(h2_frame(distance)).e_tot, abs=1e-11)
        assert result.ri == (mode != "none")
        assert result.e_corr == pytest.approx(result.e_corr_os + result.e_corr_ss, abs=1e-12)
        assert result.e_tot == pytest.approx(rhf.energy() + result.e_corr, abs=1e-12)
        assert frame.meta["energy"] == pytest.approx(result.e_tot * 27.211386245988, abs=1e-8)
    rhf.ri = "JK"
    empty = scf.MP2(rhf, frozen=1).run(h2_frame())
    assert empty.ri and empty.frozen == 1 and empty.e_corr == 0


_HAS_CUDA = "CudaRHF" in scf.__all__


@pytest.mark.parametrize("prefix", ["", "Cuda"] if _HAS_CUDA else [""])
def test_mp2_publishes_correlated_total_and_retains_rhf_energy(prefix):
    frame = h2_frame()
    rhf = getattr(scf, prefix + "RHF")("STO-3G", tol=1e-12)
    if not prefix:
        rhf.set_threads(1)
    method = getattr(scf, prefix + "MP2")(rhf)
    result = method.run(frame)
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
    assert method.run(h2_frame(0.90)).e_tot != pytest.approx(first)
    assert result.e_tot == first
    assert method.run(h2_frame()).e_tot == pytest.approx(first, abs=1e-10)

    real = h2_frame()
    real.meta["units_style"] = "real"
    repeated = method.run(real)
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
    mf.init_guess = "minao"
    mf.conv_tol_grad = 1e-11
    mf.diis_space = 12
    method = constructor(mf)
    frame = diatomic_frame(1.2075, element=8, mass=15.999)
    result = method.run(frame)
    assert isinstance(result, scf.MP2Result)
    assert method.frozen == result.frozen == 0 and not result.ri
    assert mf.converged() and result.e_corr_ss < 0 and result.e_corr_os < 0
    assert result.e_corr == pytest.approx(result.e_corr_os + result.e_corr_ss, abs=1e-12)
    assert result.e_tot == pytest.approx(mf.energy() + result.e_corr, abs=1e-12)
    assert frame.meta["energy"] / 27.211386245988 == pytest.approx(result.e_tot, abs=1e-12)
    del mf
    gc.collect()
    stretched = diatomic_frame(1.25, element=8, mass=15.999)
    assert method.run(stretched).e_tot != pytest.approx(result.e_tot)
    assert method.run(frame).e_tot == pytest.approx(result.e_tot, abs=1e-10)


@pytest.mark.parametrize("reference", [scf.UHF, scf.ROHF])
def test_mp2_open_shell_rejects_frozen_core_and_scaling(reference):
    mf = reference("STO-3G", 1, 1)
    with pytest.raises(ValueError, match="nonnegative"):
        scf.MP2(mf, frozen=-1)
    with pytest.raises(ValueError, match="frozen-core"):
        scf.MP2(mf, frozen=1).run(h2_frame())
    with pytest.raises(ValueError, match="CPU RHF"):
        scf.MP2(mf, ss_scale=0.0)


def test_mp2_reference_dispatch():
    assert isinstance(scf.MP2(rhf=scf.RHF("STO-3G")), scf.MP2)
    with pytest.raises(TypeError, match="requires"):
        scf.MP2(scf.GHF("STO-3G", 2))



def test_cpu_mp3_publishes_correlated_total_and_retains_rhf_energy():
    frame = h2_frame()
    rhf = scf.RHF("STO-3G", tol=1e-12)
    rhf.set_threads(1)
    result = scf.MP3(rhf).run(frame)
    assert isinstance(result, scf.MP3Result)
    assert result.frozen == 0 and rhf.converged()
    # H2/STO-3G pins from regressions/scf/mp2/mp3-h2-sto3g.cpp.
    assert result.e_corr_mp2 == pytest.approx(-0.013138073590, abs=1e-6)
    assert result.e_corr_mp3 == pytest.approx(-0.004836072637, abs=1e-6)
    assert result.e_corr == pytest.approx(result.e_corr_mp2 + result.e_corr_mp3, abs=1e-12)
    assert result.e_tot == pytest.approx(rhf.energy() + result.e_corr, abs=1e-12)
    assert frame.meta["energy"] == pytest.approx(result.e_tot * 27.211386245988, abs=1e-8)
    for key, value in (("fx", 0.125), ("fy", -0.25), ("fz", 0.5)):
        np.testing.assert_array_equal(np.asarray(frame["atoms"][key]), np.full(2, value))


@pytest.mark.parametrize(
    ("name", "components"),
    [
        ("MP2", ("e_corr_os", "e_corr_ss")),
        ("MP3", ("e_corr_mp2", "e_corr_mp3")),
    ],
)
def test_cpu_correlation_keeps_reference_alive_and_checks_frozen_occupation(name, components):
    cls = getattr(scf, name)
    rhf = scf.RHF("STO-3G")
    rhf.set_threads(1)
    method = cls(rhf, frozen=1)
    del rhf
    result = method.run(h2_frame())
    assert method.frozen == result.frozen == 1
    assert result.e_corr == 0.0
    assert all(getattr(result, field) == 0.0 for field in components)

    rhf = scf.RHF("STO-3G")
    rhf.set_threads(1)
    with pytest.raises(ValueError, match="frozen"):
        cls(rhf, frozen=-1)
    frame = h2_frame()
    with pytest.raises(ValueError, match="frozen"):
        cls(rhf, frozen=2).run(frame)
    assert frame.meta["energy"] == -314.15


@pytest.mark.parametrize(
    "scales, expected_corr",
    [
        ({}, -0.035545651646918),
        ({"os_scale": 1.0, "ss_scale": 1.0}, -0.035545651646918),
        ({"os_scale": 1.2, "ss_scale": 1 / 3}, -0.040895594622714),
        ({"os_scale": 1.3, "ss_scale": 0.0}, -0.043570566110612),
        ({"os_scale": 0.25, "ss_scale": 1.75}, -0.011931160254476714),
        ({"os_scale": 0.0, "ss_scale": 1.0}, -0.002029831561832),
    ],
)
def test_mp2_spin_scaling(scales, expected_corr):
    # PySCF 2.15.1, regressions/scf/mp2/spin-scaling.jsonl
    frame = water_frame()
    rhf = scf.RHF("STO-3G", tol=1e-12)
    rhf.set_threads(1)
    rhf.conv_tol_grad = 1e-8
    method = scf.MP2(rhf, **scales)
    result = method.run(frame)
    hf = -74.96302313846287
    np.testing.assert_allclose(
        [rhf.energy(), result.e_corr_os, result.e_corr_ss, result.e_corr, result.e_tot],
        [hf, -0.033515820085086, -0.002029831561832, expected_corr, hf + expected_corr],
        atol=1e-8,
        rtol=0,
    )
    assert frame.meta["energy"] == pytest.approx(result.e_tot * 27.211386245988, abs=1e-8, rel=0)
    for name in ("os_scale", "ss_scale"):
        assert getattr(method, name) == scales.get(name, 1.0)


def test_mp2_scale_arguments():
    rhf = scf.RHF("STO-3G")
    method = scf.MP2(rhf, 1, ss_scale=0.0)
    result = method.run(water_frame())
    assert method.frozen == result.frozen == 1
    assert method.os_scale == 1.0 and result.e_corr == result.e_corr_os < 0
    for name in ("os_scale", "ss_scale"):
        with pytest.raises(AttributeError):
            setattr(method, name, 2.0)
        for invalid in (np.nan, np.inf, -np.inf):
            with pytest.raises(ValueError, match="finite"):
                scf.MP2(rhf, **{name: invalid})
        with pytest.raises(TypeError):
            scf.MP3(rhf, **{name: 1.0})
    with pytest.raises(TypeError):
        scf.MP2(rhf, 0, 1.2, 1 / 3)
    with pytest.raises(ValueError, match="nonnegative"):
        scf.MP2(rhf, -1, os_scale=1.2)


@pytest.mark.skipif(not _HAS_CUDA, reason="extension built without CUDA HF")
def test_mp2_cuda_dispatch_requires_unit_scales():
    rhf = scf.CudaRHF("STO-3G")
    assert isinstance(scf.MP2(rhf, os_scale=1.0, ss_scale=1.0), scf.CudaMP2)
    for name in ("os_scale", "ss_scale"):
        with pytest.raises(ValueError, match="CPU RHF"):
            scf.MP2(rhf, **{name: 0.0})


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


def test_cpu_casscf_keeps_reference_alive_and_recomputes_geometry():
    method = scf.CASSCF(scf.RHF("STO-3G", tol=1e-12), ncas=2, nelecas=2)
    gc.collect()
    first = method.run(h2_frame())
    density = first.density
    second = method.run(h2_frame(1.1))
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
    for field in ("e_casscf", "e_corr", "ncore", "ncas", "nelecas", "converged", "iterations"):
        with pytest.raises(AttributeError):
            setattr(first, field, getattr(first, field))


@pytest.mark.parametrize("style,ev_factor", [("electronic", 1.0), ("real", 23.060547830619)])
def test_cpu_casscf_writes_optimized_total_in_frame_units(style, ev_factor):
    frame = water_frame()
    frame.meta["units_style"] = style
    rhf = scf.RHF("STO-3G", tol=1e-12)
    result = scf.CASSCF(rhf, 2, 2).run(frame)
    assert result.converged and result.iterations >= 2
    assert result.density.shape == (7, 7)
    np.testing.assert_allclose(result.density, result.density.T, atol=1e-14, rtol=0)
    assert (result.ncore, result.ncas, result.nelecas) == (4, 2, 2)
    assert result.e_corr < 0
    assert result.e_casscf == pytest.approx(rhf.energy() + result.e_corr, abs=1e-12)
    assert frame.meta["units_style"] == style
    assert frame.meta["energy"] == pytest.approx(result.e_casscf * 27.211386245988 * ev_factor, abs=1e-8)


def test_cpu_casscf_refreshes_reference_populations():
    rhf = scf.RHF("STO-3G", tol=1e-12)
    method = scf.CASSCF(rhf, 2, 2)
    hydrogen = h2_frame()
    method.run(hydrogen)
    np.testing.assert_allclose(rhf.lowdin_charge(hydrogen), [0, 0], atol=1e-12)

    water = water_frame()
    method.run(water)
    charges = rhf.lowdin_charge(water)
    rhf.run(water)
    np.testing.assert_allclose(charges, rhf.lowdin_charge(water), atol=1e-12)


def test_cpu_casscf_rejects_invalid_reference_and_active_space():
    with pytest.raises(TypeError):
        scf.CASSCF(scf.UHF("STO-3G", n_alpha=1, n_beta=1), 2, 2)
    rhf = scf.RHF("STO-3G")
    with pytest.raises(ValueError, match="ncas"):
        scf.CASSCF(rhf, 0, 2)
    with pytest.raises(ValueError, match="nelecas"):
        scf.CASSCF(rhf, 2, 1)
    with pytest.raises(ValueError, match="orb_tol"):
        scf.CASSCF(rhf, 2, 2, orb_tol=0, max_macro=1)
    with pytest.raises(ValueError, match="exceeds n_mo"):
        scf.CASSCF(rhf, 3, 2).run(h2_frame())
    # A nonzero core makes ncore + INT_MAX overflow a signed int.
    with pytest.raises(ValueError, match="exceeds n_mo"):
        scf.CASSCF(rhf, np.iinfo(np.intc).max, 0).run(h2_frame())


def test_cpu_casscf_exhausted_macroiterations_preserve_frame():
    frame = water_frame()
    frame.meta["energy"] = -314.15
    rhf = scf.RHF("STO-3G", tol=1e-12)
    rhf.run(h2_frame())
    method = scf.CASSCF(rhf, 2, 2, orb_tol=1e-8, max_macro=1)
    with pytest.raises(ValueError, match="orbital gradient did not converge"):
        method.run(frame)
    assert frame.meta["energy"] == -314.15
    with pytest.raises(RuntimeError, match="requires a converged solve"):
        rhf.lowdin_charge(frame)


def shifted_water(basis, shift, cycles):
    method = scf.RHF(basis, tol=1e-12, max_iter=cycles)
    method.init_guess = "hcore"
    method.damping = 0.0
    method.diis_space = 8
    method.diis_start_cycle = 1
    method.conv_tol_grad = 1e-8
    method.level_shift = shift
    method.run(water_frame())
    return method


# PySCF 2.15.1, regressions/scf/rhf/rhf_level_shift_pyscf.jsonl
@pytest.mark.parametrize("basis, reference", [
    ("STO-3G", -74.96302313846289),
    ("6-31G", -75.98397447272188),
])
def test_rhf_level_shift_preserves_physical_energy(basis, reference):
    energies = []
    for shift in (0.0, 0.5, 2.0):
        method = shifted_water(basis, shift, 200)
        assert method.converged() and 0 < method.iterations() <= 200
        assert method.energy() == pytest.approx(reference, abs=1e-8)
        energies.append(method.energy())
    assert max(energies) - min(energies) < 1e-9


@pytest.mark.parametrize("basis, first", [
    ("STO-3G", [-74.94578796107844, -74.79911550040602, -74.06075985372465]),
    ("6-31G", [-70.82779716915411, -73.53958112325125, -74.98557329804144]),
])
def test_rhf_level_shift_changes_first_update(basis, first):
    # Iteration one evaluates the core guess. Two evaluates its successor.
    for shift, reference in zip((0.0, 0.5, 2.0), first, strict=True):
        method = shifted_water(basis, shift, 2)
        assert not method.converged() and method.iterations() == 2
        assert method.energy() == pytest.approx(reference, abs=1e-8)
    assert abs(first[0] - first[2]) > 0.1
    assert shifted_water(basis, 0.0, 2).energy() != pytest.approx(first[2], abs=1e-8)


@pytest.mark.parametrize("space,start,budget", [(2, 1, 5), (8, 4, 4)])
def test_rhf_run_refreshes_diis_controls(space, start, budget):
    reused, fresh = (scf.RHF("def2-SVP", tol=1e-12, max_iter=budget) for _ in range(2))
    for method in (reused, fresh):
        method.init_guess = "hcore"
        method.damping = 0.0
        method.conv_tol_grad = 1e-8
        method.set_threads(1)
    reused.diis_space = 8
    reused.diis_start_cycle = 1
    reused.run(water_frame())
    original = reused.energy()
    for method in (reused, fresh):
        method.diis_space = space
        method.diis_start_cycle = start
        assert (method.diis_space, method.diis_start_cycle) == (space, start)
        method.run(water_frame())
        assert not method.converged() and method.iterations() == budget
    assert abs(original - fresh.energy()) > 1e-7
    assert reused.energy() == pytest.approx(fresh.energy(), rel=0, abs=1e-10)


@pytest.mark.parametrize("diis", [True, False])
@pytest.mark.parametrize("geometry,hf,corr,total", [
    (h2_frame, -1.1167593073964255, -0.013138073589533015, -1.1298973809859585),
    (water_frame, -74.96302313846289, -0.035668770408161674, -74.99869190887105),
])
def test_cpu_cc2_run_publishes_correlated_energy(geometry, hf, corr, total, diis):
    import atomiverse as av

    frame = geometry()
    rhf = av.RHF("STO-3G", tol=1e-12, max_iter=200)
    method = av.CC2(rhf, diis=diis, tol=1e-12)
    assert (method.diis, method.tol, method.max_iter) == (diis, 1e-12, 100)
    result = method.run(frame)
    assert isinstance(result, av.CC2Result)
    assert rhf.converged() and method.converged() and result.converged
    assert rhf.iterations() > 0 and result.iterations > 0
    # PySCF RCCSD(cc2=True), regressions/scf/coupled-cluster/REFERENCE.md.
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
    first = method.run(h2_frame())
    assert method.run(water_frame()).e_tot != pytest.approx(first.e_tot)
    assert method.run(h2_frame()).e_tot == pytest.approx(first.e_tot, abs=1e-12)
    with pytest.raises(AttributeError):
        method.diis = False
    with pytest.raises(AttributeError):
        first.e_tot = 0.0


@pytest.mark.parametrize("controls,reason", [
    ({"max_iter": 1}, "amplitudes did not converge"),
    ({"max_iter": 0}, "max_iter"),
    ({"tol": 0.0}, "tol"),
])
def test_cpu_cc2_failed_run_preserves_frame(controls, reason):
    frame = water_frame()
    frame.meta["energy"] = -314.15
    with pytest.raises(ValueError, match=reason):
        scf.CC2(scf.RHF("STO-3G"), **controls).run(frame)
    assert frame.meta["energy"] == -314.15


def test_cpu_cc2_divergent_jacobi_preserves_frame():
    frame = water_frame()
    frame.meta["energy"] = -314.15
    for axis in ("y", "z"):
        np.asarray(frame["atoms"][axis])[:] *= 3
    positions = {axis: np.asarray(frame["atoms"][axis]).copy() for axis in "xyz"}
    method = scf.CC2(scf.RHF("STO-3G", max_iter=200), diis=False)
    with pytest.raises(ValueError, match="nonfinite"):
        method.run(frame)
    assert not method.converged()
    assert frame.meta["energy"] == -314.15
    for axis, values in positions.items():
        np.testing.assert_array_equal(np.asarray(frame["atoms"][axis]), values)


def test_mp2_frozen_water_publishes_canonical_spin_sum():
    frame = water_frame()
    rhf = scf.RHF("6-31G*", tol=1e-12, max_iter=200)
    rhf.init_guess = "hcore"
    rhf.conv_tol_grad = 1e-8
    result = scf.MP2(rhf, frozen=1).run(frame)

    assert rhf.converged()
    assert result.frozen == 1 and not result.ri
    for energy in (result.e_corr, result.e_corr_os, result.e_corr_ss):
        assert np.isfinite(energy) and energy < 0
    assert result.e_corr == pytest.approx(result.e_corr_os + result.e_corr_ss, abs=1e-10)
    hf_energy = rhf.energy()
    assert result.e_tot == pytest.approx(hf_energy + result.e_corr, abs=1e-10)
    assert frame.meta["energy"] / 27.211386245988 == pytest.approx(result.e_tot, abs=1e-10)

    all_electron = scf.MP2(rhf, frozen=0).run(frame)
    assert rhf.converged()
    assert rhf.energy() == pytest.approx(hf_energy, abs=1e-8)
    assert result.e_corr - all_electron.e_corr > 0.002


def test_rhf_damping_rejects_invalid_fractions_without_changing_state():
    method = scf.RHF("STO-3G")
    assert method.damping == 0.0
    method.damping = 0.4
    assert method.damping == 0.4
    for invalid in (-0.1, 1.0, 1.1, np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="damping"):
            method.damping = invalid
        assert method.damping == 0.4


@pytest.mark.parametrize("damping", [0.0, 0.1])
def test_rhf_damping_preserves_capped_h2_forces(damping):
    # PySCF 2.15.1, oniom_three/pin.jsonl, neutral equal masks, electronic[1].
    frame = h2_frame(0.13)
    frame["atoms"]["x"][1] = 0.78
    frame["atoms"]["y"][1] = 0.26
    method = scf.RHF("STO-3G", tol=1e-12, max_iter=100)
    method.init_guess = "minao"
    method.conv_tol_grad = 1e-9
    method.damping = damping
    forces = np.asarray(method.forces(frame))
    assert method.converged()
    assert abs(method.energy() + 1.1057376273113817) < 1e-8
    gradient = -forces * (0.52917721092 / 27.211386245988)
    expected = [[-0.08676094356965053, -0.028920314523216806, -0.014460157261608403],
                [0.08676094356965042, 0.028920314523216833, 0.014460157261608403]]
    np.testing.assert_allclose(gradient, expected, atol=1e-6, rtol=0)
    assert np.linalg.norm(gradient.sum(axis=0)) < 1e-8
    for axis, key in enumerate(("fx", "fy", "fz")):
        np.testing.assert_array_equal(frame["atoms"][key], forces[:, axis])


def test_rhf_damping_changes_early_density_but_preserves_water_energy():
    # PySCF 2.15.1, regressions/scf/rhf/damping/REFERENCE.md
    histories = []
    for damping, reference in ((0.0, -74.9630231384629), (0.4, -74.96302313846287)):
        energies = []
        for limit in (1, 2, 3, 200):
            method = scf.RHF("STO-3G", tol=1e-12, max_iter=limit)
            method.init_guess = "hcore"
            method.damping = damping
            method.conv_tol_grad = 1e-8
            method.diis_space = 8
            method.diis_start_cycle = 5
            method.run(water_frame())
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
    first = method.run(h2_frame())
    second = method.run(h2_frame(1.1))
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
    result = fci(rhf).run(frame)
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
        ("RTTDHF", ()),
    ],
)
@pytest.mark.parametrize("prior", ["fresh", "water", "water_with_populations"])
def test_mulliken_tracks_rhf_reference(name, args, prior):
    rhf = scf.RHF("STO-3G")
    if prior != "fresh":
        rhf.run(water_frame())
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
    method.run(h2_frame(), *args)
    assert rhf.converged()
    charges, spins = rhf.mulliken()
    np.testing.assert_allclose(charges, np.zeros(2), atol=1e-12)
    np.testing.assert_array_equal(spins, np.zeros(2))
    with pytest.raises(RuntimeError, match="molpy.Frame"):
        method.run(object(), *args)
    with pytest.raises(RuntimeError, match="converged"):
        rhf.mulliken()


def test_cpu_fci_requires_closed_shell_rhf():
    with pytest.raises(TypeError):
        scf.FCI(scf.UHF("STO-3G", n_alpha=1, n_beta=1))
    with pytest.raises(TypeError):
        scf.FCI(scf.RHF("STO-3G"), frozen=1)


@pytest.mark.parametrize(("basis", "cycles", "reason"), [
    ("STO-3G", 1, "SCF reference did not converge"),
    ("6-31G", 200, "N_det=1656369"),
    ("6-31G*", 200, "ncas=19"),
])
def test_cpu_fci_failure_does_not_publish_reference(basis, cycles, reason):
    frame = water_frame()
    frame.meta["energy"] = -314.15
    with pytest.raises(ValueError, match=reason):
        scf.FCI(scf.RHF(basis, tol=1e-12, max_iter=cycles)).run(frame)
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
        scf.CudaFCI(scf.CudaRHF("STO-3G")).run(frame)
    assert frame.meta["energy"] == -314.15
    frame = h2_frame()
    with pytest.raises(RuntimeError, match="converge"):
        scf.CudaFCI(scf.CudaRHF("STO-3G", max_iter=1)).run(frame)
    assert frame.meta["energy"] == -314.15


# PySCF 2.15.1, regressions/scf/green-function/REFERENCE.md.
@pytest.mark.parametrize("geometry,corr,total,trace,roots", [
    (h2_frame, -0.02063307374892477, -1.1373923811453504, 1.6121182757761747,
     [1.5708521282783123]),
    (water_frame, -0.05232304225749882, -75.01534618072036, 53.95869435376642, [
        1.0708106512662552, 1.136906216347588, 1.1805315744990035, 1.250462615172865,
        1.4192114291403697, 1.61067521605489, 2.114956630597936, 2.13471737951324,
        20.909562591728655, 21.026213964928626,
    ]),
])
def test_cpu_direct_rpa_full_spectrum(geometry, corr, total, trace, roots):
    import atomiverse as av

    assert av.DirectRPA is scf.DirectRPA
    assert av.DirectRPAResult is scf.DirectRPAResult
    frame = geometry()
    rhf = scf.RHF("STO-3G", tol=1e-12)
    rhf.run(frame)
    assert rhf.converged()
    reference = rhf.energy()
    energy = frame.meta["energy"]
    response = av.DirectRPA(rhf)
    del rhf
    gc.collect()
    for _ in range(2):
        result = response.run()
        assert isinstance(result, scf.DirectRPAResult)
        assert frame.meta["energy"] == energy
        assert (result.e_corr, result.e_tot, result.tr_A) == pytest.approx(
            (corr, total, trace), abs=1e-6, rel=0)
        poles = result.omega_ha
        assert len(poles) == len(roots)
        assert poles == sorted(poles) and all(math.isfinite(x) and x > 0 for x in poles)
        assert poles == pytest.approx(roots, abs=1e-6, rel=0)
        assert result.e_corr == pytest.approx(
            (math.fsum(poles) - result.tr_A) / 2, abs=1e-12, rel=0)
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
    rhf.run(water_frame())
    assert not rhf.converged()
    with pytest.raises(RuntimeError, match="no SCF result"):
        response.run()


def test_cpu_direct_rpa_rejects_stale_reference_and_recovers():
    rhf = scf.RHF("STO-3G", tol=1e-12)
    response = scf.DirectRPA(rhf)
    rhf.run(h2_frame())
    assert len(response.run().omega_ha) == 1
    with pytest.raises(RuntimeError, match="from_molpy"):
        rhf.run(molpy.Frame())
    with pytest.raises(RuntimeError, match="completed RHF"):
        response.run()
    rhf.run(water_frame())
    assert len(response.run().omega_ha) == 10


def test_cpu_g0w0_keeps_reference_and_returns_read_only_spectrum():
    import atomiverse as av

    frame = h2_frame()
    rhf = scf.RHF("STO-3G", tol=1e-12)
    rhf.run(frame)
    assert rhf.converged()
    assert rhf.energy() == pytest.approx(-1.116759307396, abs=1e-6)
    energy = frame.meta["energy"]
    assert av.G0W0 is scf.G0W0 and av.G0W0Result is scf.G0W0Result
    gw = scf.G0W0(rhf)
    del rhf
    gc.collect()
    result = gw.run()
    assert isinstance(result, scf.G0W0Result) and result.converged
    assert frame.meta["energy"] == energy
    assert result.n_occ == 1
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
    # PySCF GWExact 2.15.1, regressions/scf/green-function/REFERENCE.md.
    frame = water_frame()
    rhf = scf.RHF("STO-3G", tol=1e-12)
    rhf.run(frame)
    assert rhf.converged()
    result = scf.G0W0(rhf).run()
    assert result.converged and result.n_occ == 5
    assert rhf.energy() == pytest.approx(-74.963023138463, abs=1e-6)
    assert result.mf_energy_ha == pytest.approx([
        -20.241863045167, -1.268161902909, -0.617564542725, -0.453021688282,
        -0.391236770325, 0.605171883385, 0.741597532761,
    ], abs=1e-5)
    assert result.qp_energy_ha == pytest.approx([
        -20.036423491313, -1.186030709515, -0.616199744189, -0.417155182418,
        -0.330716155094, 0.608870197065, 0.743903094266,
    ], abs=1e-5)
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
    rhf.run(water_frame())
    assert not rhf.converged()
    with pytest.raises(RuntimeError, match="no SCF result"):
        gw.run()


@pytest.mark.skipif(not _HAS_CUDA, reason="extension built without CUDA HF")
@pytest.mark.parametrize("method", ["MP2", "CudaMP2"])
def test_cuda_mp2_frozen_water_matches_cpu(method):
    frame = water_frame()
    cpu = scf.RHF("STO-3G", tol=1e-12, max_iter=200)
    cpu.init_guess = "hcore"
    cpu.conv_tol_grad = 1e-8
    cuda = scf.CudaRHF("STO-3G", tol=1e-12, max_iter=200)
    expected = scf.MP2(cpu, frozen=1).run(frame)
    frame_energy = frame.meta["energy"]
    frame.meta["energy"] = 0.0
    actual = getattr(scf, method)(cuda, frozen=1).run(frame)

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
    with pytest.raises(ValueError, match="frozen"):
        scf.CudaMP2(rhf, frozen=-1)
    method = scf.CudaMP2(rhf, frozen=1)
    del rhf
    gc.collect()
    result = method.run(h2_frame())
    assert method.frozen == result.frozen == 1
    assert result.e_corr == result.e_corr_os == result.e_corr_ss == 0.0
    assert scf.CudaMP2(scf.CudaRHF("STO-3G")).run(h2_frame()).e_corr < 0
    assert scf.MP2(scf.CudaRHF("STO-3G")).run(h2_frame()).e_corr < 0


@pytest.mark.skipif(not _HAS_CUDA, reason="extension built without CUDA HF")
def test_cuda_mp2_failure_preserves_frame_and_invalidates_reference():
    rhf = scf.CudaRHF("STO-3G")
    scf.CudaMP2(rhf).run(h2_frame())
    frame = h2_frame()
    with pytest.raises(ValueError, match="frozen"):
        scf.CudaMP2(rhf, frozen=2).run(frame)
    with pytest.raises(RuntimeError, match="standalone"):
        rhf.energy()
    with pytest.raises(RuntimeError, match="converge"):
        scf.CudaMP2(scf.CudaRHF("STO-3G", max_iter=1)).run(frame)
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
    import atomiverse as av

    cls = getattr(scf, name)
    assert getattr(av, name) is cls and name in av.__all__
    method = cls("STO-3G", tol=1e-10, max_iter=100, **args)
    with pytest.raises(RuntimeError, match="standalone"):
        method.energy()
    frame = h2_frame()
    method.run(frame)
    assert method.converged() and method.last_scf_on_device()
    assert not method.last_force_on_device()
    for key, value in (("fx", 0.125), ("fy", -0.25), ("fz", 0.5)):
        np.testing.assert_array_equal(np.asarray(frame["atoms"][key]), np.full(2, value))
    forces = np.asarray(method.forces(frame))
    assert forces.shape == (2, 3) and np.isfinite(forces).all()
    assert method.last_force_on_device()
    for axis, key in enumerate(("fx", "fy", "fz")):
        np.testing.assert_allclose(np.asarray(frame["atoms"][key]), forces[:, axis], atol=1e-12)
    saved = forces.copy()
    method.run(frame)
    np.testing.assert_array_equal(forces, saved)
    assert not method.last_force_on_device()
    assert frame.meta["energy"] == pytest.approx(method.energy() * 27.211386245988, abs=1e-8)


@pytest.mark.skipif(not _HAS_CUDA, reason="extension built without CUDA HF")
def test_cuda_nonconvergence_does_not_publish_failed_frame():
    frame = h2_frame()
    method = scf.CudaRHF("STO-3G", max_iter=1)
    with pytest.raises(RuntimeError, match="converge"):
        method.run(frame)
    assert frame.meta["energy"] == -314.15
    np.testing.assert_array_equal(np.asarray(frame["atoms"]["fx"]), [0.125, 0.125])
    with pytest.raises(RuntimeError, match="standalone"):
        method.energy()


@pytest.mark.skipif(not _HAS_CUDA, reason="extension built without CUDA HF")
def test_cuda_rks_restricted_grid_contract():
    import atomiverse as av

    assert av.CudaRKS is scf.CudaRKS
    with pytest.raises(ValueError, match="LSDA"):
        scf.CudaRKS("STO-3G", "PBE")
    method = scf.CudaRKS("STO-3G", "LSDA")
    assert method.grid == "MatchPySCF" and method.xc == "LSDA"
    with pytest.raises(RuntimeError, match="convergence"):
        method.grid_electrons()
    frame = h2_frame()
    limited = scf.CudaRKS("STO-3G", "LSDA", max_iter=1)
    with pytest.raises(RuntimeError, match="converge"):
        limited.run(frame)
    assert not limited.converged() and limited.iterations() == 0
    assert frame.meta["energy"] == -314.15


def test_mp2_hessian_keeps_reference_and_preserves_frame():
    import atomiverse
    driver = atomiverse.MP2Hessian(scf.MP2(scf.RHF("STO-3G", tol=1e-12)))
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
    assert energy == pytest.approx(scf.MP2(scf.RHF("STO-3G", tol=1e-12)).run(frame).e_tot * 27.211386245988)


def test_mp2_hessian_rejects_frozen_and_failed_reference():
    frame = water_frame()
    saved = [np.asarray(frame["atoms"][key]).copy() for key in "xyz"]
    with pytest.raises(ValueError, match="frozen"):
        scf.MP2Hessian(scf.MP2(scf.RHF("STO-3G"), frozen=1)).run(frame)
    with pytest.raises(ValueError, match="converge"):
        scf.MP2Hessian(scf.MP2(scf.RHF("STO-3G", max_iter=1))).run(frame)
    for key, values in zip("xyz", saved):
        np.testing.assert_array_equal(frame["atoms"][key], values)


def test_stability_reads_latest_reference_and_owns_results():
    rhf = scf.RHF("STO-3G")
    analysis = scf.Stability(rhf)
    with pytest.raises(RuntimeError, match="no SCF result"):
        analysis.run()
    frame = h2_frame()
    rhf.run(frame)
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
    rhf.run(h2_frame(1.5))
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


@pytest.mark.parametrize("option", [
    {"select_cutoff": -1}, {"ci_coeff_cutoff": 1}, {"max_space": 1},
    {"max_strings": 4097}, {"tol": float("nan")}, {"max_cycle": 0},
    {"start_tol": 0}, {"tol_decay_rate": 2}, {"level_shift": 0},
])
def test_selected_ci_rejects_invalid_controls(option):
    with pytest.raises(ValueError, match="SelectedCI"):
        scf.SelectedCI(scf.RHF(basis="STO-3G"), **option)


def test_selected_ci_owns_reference_and_returns_independent_arrays():
    import atomiverse as av

    method = av.SelectedCI(scf.RHF(basis="STO-3G", tol=1e-12), select_cutoff=0,
                           ci_coeff_cutoff=0, max_strings=2)
    gc.collect()
    frame = h2_frame()
    result = method.run(frame)
    assert isinstance(result, av.SelectedCIResult)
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
    result = scf.SelectedCI(rhf, select_cutoff=0.1, ci_coeff_cutoff=0.01).run(frame)
    assert result.coefficients.shape == (1, 1)
    assert result.e_tot - rhf.energy() == pytest.approx(result.e_corr, abs=1e-12)
    assert frame.meta["energy"] == pytest.approx(result.e_tot * 627.5094740631, rel=1e-7)


@pytest.mark.parametrize("method", ["adc2", "adc2x"])
def test_adc_neutral_excitations(method):
    import atomiverse

    frame = h2_frame()
    rhf = scf.RHF("STO-3G")
    solve = getattr(atomiverse.ADC(rhf), method)
    with pytest.raises(RuntimeError, match="no SCF result"):
        solve()
    rhf.run(frame)
    energy = frame.meta["energy"]
    result = solve()
    assert type(result) is scf.ADC2Result is atomiverse.ADC2Result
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
    rhf.run(h2_frame())
    solve = getattr(scf.ADC(rhf), method)
    for count in (-1, 0, 2):
        with pytest.raises(ValueError, match="n_states"):
            solve(n_states=count)


def test_nevpt2_full_space_identity_and_reference_lifetime():
    method = scf.NEVPT2(scf.RHF("STO-3G", tol=1e-12))
    gc.collect()
    result = method.run(h2_frame(), ncas=2, nelecas=2)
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
    result = scf.NEVPT2(rhf).run(frame, 2, 2)
    assert result.converged and (result.ncore, result.nvirt) == (4, 1)
    assert np.isfinite(result.e_corr) and result.e_corr < 0
    assert result.e_nevpt2 == result.e_casscf + result.e_corr
    assert frame.meta["energy"] == pytest.approx(rhf.energy() * 27.211386245988, abs=1e-8)


def test_nevpt2_rejects_invalid_reference_and_active_space():
    with pytest.raises(TypeError):
        scf.NEVPT2(scf.UHF("STO-3G", n_alpha=1, n_beta=1))
    method = scf.NEVPT2(scf.RHF("STO-3G"))
    for dimensions in [(0, 2), (2, 1), (3, 2), (2, 4), (2**31 - 1, 0)]:
        with pytest.raises(ValueError):
            method.run(h2_frame(), *dimensions)


@pytest.mark.skipif(not _HAS_CUDA, reason="extension built without CUDA HF")
@pytest.mark.parametrize("name", ["ADC", "CudaADC"])
def test_cuda_adc_retains_reference_and_uses_current_geometry(name):
    import atomiverse

    adc = getattr(atomiverse, name)(rhf=scf.CudaRHF("STO-3G", tol=1e-12))
    gc.collect()
    assert type(adc) is scf.CudaADC is atomiverse.CudaADC
    frame = h2_frame()
    keys = ("x", "y", "z", "atomic_number", "mass", "fx", "fy", "fz")
    before = {key: np.array(frame["atoms"][key], copy=True) for key in keys}
    first = adc.ip_adc2(frame)
    assert type(first) is atomiverse.IPADC2Result
    assert len(first.energy_ev) == 1
    core = adc.cvs_ip_adc2(frame=frame, n_core=1)
    assert type(core) is atomiverse.IPADC2Result
    assert core.energy_ev == pytest.approx(first.energy_ev, rel=1e-9, abs=0)
    assert core.e_corr_mp2_ha == pytest.approx(first.e_corr_mp2_ha, rel=1e-9, abs=0)
    assert frame.meta["energy"] == -314.15
    for key, values in before.items():
        np.testing.assert_array_equal(frame["atoms"][key], values)
    assert adc.ip_adc2(h2_frame(1.1)).energy_ev != pytest.approx(first.energy_ev)
    assert adc.ip_adc2(frame, n_states=1).energy_ev == pytest.approx(first.energy_ev)


@pytest.mark.skipif(not _HAS_CUDA, reason="extension built without CUDA HF")
def test_cuda_adc_rejects_wrong_reference_and_unconverged_rhf():
    with pytest.raises(TypeError):
        scf.CudaADC(scf.RHF("STO-3G"))
    with pytest.raises(TypeError):
        scf.ADC(scf.CudaUHF("STO-3G", n_alpha=1, n_beta=1))
    with pytest.raises(RuntimeError, match="did not converge"):
        scf.ADC(scf.CudaRHF("STO-3G", max_iter=1)).ip_adc2(water_frame())


@pytest.mark.skipif(not _HAS_CUDA, reason="extension built without CUDA HF")
def test_cuda_adc_rejects_invalid_counts():
    adc = scf.CudaADC(scf.CudaRHF("STO-3G"))
    frame = h2_frame()
    for count in (-1, 0, 2):
        with pytest.raises(ValueError, match="core"):
            adc.cvs_ip_adc2(frame, n_core=count)
        with pytest.raises(ValueError, match="root count"):
            adc.ip_adc2(frame, n_states=count)
    for count in (-1, 0, 3):
        with pytest.raises(ValueError, match="root count"):
            adc.cvs_ip_adc2(frame, 1, n_states=count)

    # Formaldehyde with all eight occupied orbitals selected has 264 configurations.
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([6, 8, 1, 1], dtype=np.uint32))
    atoms.insert("mass", np.array([12.0, 16.0, 1.0, 1.0]))
    atoms.insert("x", np.zeros(4))
    atoms.insert("y", np.array([0.0, 0.0, 0.943, -0.943]))
    atoms.insert("z", np.array([0.0, 1.21, -0.587, -0.587]))
    formaldehyde = molpy.Frame()
    formaldehyde["atoms"] = atoms
    formaldehyde.box = molpy.Box.cube(30.0)
    formaldehyde.meta["units_style"] = "electronic"
    with pytest.raises(ValueError, match="root count"):
        adc.cvs_ip_adc2(formaldehyde, n_core=8, n_states=17)


def test_adc_retains_completed_rhf_and_preserves_frame():
    import atomiverse

    frame = h2_frame()
    rhf = scf.RHF("STO-3G")
    adc = atomiverse.ADC(rhf=rhf)
    assert isinstance(adc, scf.ADC)
    with pytest.raises(RuntimeError, match="no SCF result"):
        adc.ip_adc2()
    rhf.run(frame)
    energy = frame.meta["energy"]
    result = adc.ip_adc2()
    assert isinstance(result, atomiverse.IPADC2Result)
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
    rhf.run(h2_frame())
    adc = scf.ADC(rhf)
    for count in (0, 2):
        with pytest.raises(ValueError):
            adc.ip_adc2(count)
        with pytest.raises(ValueError):
            adc.cvs_ip_adc2(count)
    assert len(adc.cvs_ip_adc2(1, n_states=2).energy_ev) == 2
    for count in (0, 3):
        with pytest.raises(ValueError):
            adc.cvs_ip_adc2(1, count)


def test_ea_adc2_reads_latest_retained_reference():
    import atomiverse

    rhf = scf.RHF("STO-3G")
    adc = scf.ADC(rhf)
    with pytest.raises(RuntimeError, match="no SCF result"):
        adc.ea_adc2()
    rhf.run(h2_frame(0.9))
    first = adc.ea_adc2()
    assert isinstance(first, atomiverse.EAADC2Result)
    for field in ("energy_ev", "spec_factor", "e_corr_mp2_ha"):
        with pytest.raises(AttributeError):
            setattr(first, field, getattr(first, field))
    frame = h2_frame()
    rhf.run(frame)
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
    rhf.run(frame)
    assert rhf.converged()
    adc = scf.ADC(rhf)
    full = adc.ea_adc2(4 + 11 * 4**2)
    for count in (1, 4, 5, 12):
        partial = adc.ea_adc2(count)
        np.testing.assert_allclose(partial.energy_ev, full.energy_ev[:count], atol=1e-9, rtol=0)
        np.testing.assert_allclose(
            partial.spec_factor[:4], full.spec_factor[:min(count, 4)], atol=1e-9, rtol=0
        )
    # The eightfold satellite admits arbitrary rotations within its eigenspace.
    np.testing.assert_allclose(full.energy_ev[4:12], full.energy_ev[4], atol=1e-9, rtol=0)
    assert full.energy_ev[12] > full.energy_ev[11] + 1e-9
    assert sum(partial.spec_factor[4:12]) == pytest.approx(sum(full.spec_factor[4:12]), abs=1e-9)


def test_ea_adc2_rejects_invalid_root_count():
    rhf = scf.RHF("STO-3G")
    rhf.run(h2_frame())
    adc = scf.ADC(rhf)
    for count in (-1, 0, 3):
        with pytest.raises(ValueError, match="n_states"):
            adc.ea_adc2(count)


def test_cpu_ccsd_keeps_reference_alive_and_publishes_total():
    method = scf.CCSD(scf.RHF("STO-3G", tol=1e-12))
    gc.collect()
    assert (method.diis, method.tol, method.max_iter) == (True, 1e-10, 100)
    frame = h2_frame()
    result = method.run(frame)
    assert isinstance(result, scf.CCSDResult)
    assert result.converged and method.converged() and result.iterations > 0
    assert result.e_corr < 0
    assert frame.meta["energy"] == pytest.approx(result.e_tot * 27.211386245988, abs=1e-8)
    for obj, fields in [(result, ("e_corr", "e_tot", "iterations", "converged")),
                        (method, ("diis", "tol", "max_iter"))]:
        for field in fields:
            with pytest.raises(AttributeError):
                setattr(obj, field, getattr(obj, field))


def test_cpu_ccsd_requires_all_electron_rhf():
    with pytest.raises(TypeError):
        scf.CCSD(scf.UHF("STO-3G", n_alpha=1, n_beta=1))
    with pytest.raises(TypeError):
        scf.CCSD(scf.RHF("STO-3G"), frozen=1)


def test_cpu_ccsd_reports_amplitude_failure():
    method = scf.CCSD(scf.RHF("STO-3G"), diis=False, tol=1e-11, max_iter=1)
    assert (method.diis, method.tol, method.max_iter) == (False, 1e-11, 1)
    with pytest.raises(ValueError, match="amplitudes did not converge"):
        method.run(h2_frame())
    assert not method.converged()


def test_casci_keeps_reference_alive_and_preserves_rhf_frame_energy():
    import atomiverse as av

    assert av.CASCI is scf.CASCI and av.CASCIResult is scf.CASCIResult
    method = av.CASCI(av.RHF(basis="STO-3G", tol=1e-12))
    gc.collect()
    frame = h2_frame()
    result = method.run(frame, ncas=2, nelecas=2)
    assert isinstance(result, scf.CASCIResult)
    assert (result.ncore, result.ncas, result.nelecas) == (0, 2, 2)
    assert result.e_cas < result.e_casci
    assert result.e_corr < 0
    assert frame.meta["energy"] == pytest.approx(
        (result.e_casci - result.e_corr) * 27.211386245988, abs=1e-8
    )
    with pytest.raises(AttributeError):
        result.e_casci = 0.0
    with pytest.raises(AttributeError):
        result.e_cas = 0.0


def test_casci_rejects_odd_active_electron_count_without_frame_write():
    frame = h2_frame()
    with pytest.raises(ValueError, match="even nelecas"):
        scf.CASCI(scf.RHF(basis="STO-3G")).run(frame, 2, 1)
    assert frame.meta["energy"] == -314.15
