"""Frame and result ownership at the periodic GPW boundary."""

from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from threading import Barrier

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_GPW")

import atomiverse as atv
from atomiverse import gpw
from atomiverse.gpw import GpwDft, Kind, KPointList, MonkhorstPack

BASIS = "DZV-GTH-PADE"
PP = "GTH-PBE-q1"


def hydrogen(numbers=(1, 1), box=True, shift=0.0):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.meta["energy"] = 42.0
    atoms = molpy.Block()
    n = len(numbers)
    for axis, pos in zip("xyz", ([2.8 + shift, 3.5], [2.7, 3.0], [2.3, 2.6]), strict=True):
        atoms.insert(axis, np.array(pos[:n]))
        atoms.insert("f" + axis, np.full(n, 7.0))
    atoms.insert("mass", np.full(n, 1.008))
    if numbers[0] is not None:
        atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    frame["atoms"] = atoms
    if box:
        frame.box = molpy.Box.cube(6.0)
    return frame


@pytest.fixture
def h():
    return Kind(1, BASIS, PP)


def test_constructor(h):
    assert h.atomic_number == 1
    assert Kind(13, "DZVP-MOLOPT-SR-GTH", "GTH-PBE-q3").atomic_number == 13
    assert GpwDft([h], 80, "PBEsol").xc == "PBEsol"
    for z, basis, pp in [
        (0, BASIS, PP),
        (257, BASIS, PP),
        (1, "bad", PP),
        (1, BASIS, "bad"),
    ]:
        with pytest.raises((ValueError, RuntimeError)):
            Kind(z, basis, pp)
    for kinds, cutoff, xc in [
        ([], 80, "PBE"),
        ([h, h], 80, "PBE"),
        ([h], 0, "PBE"),
        ([h], 80, "PBE0"),
    ]:
        with pytest.raises(ValueError, match=r"Kind|cutoff_ry|not a GPW functional"):
            GpwDft(kinds, cutoff, xc)


@pytest.mark.parametrize(
    "call, name",
    [
        (lambda m: m.set_convergence(np.nan), "tol"),
        (lambda m: m.set_convergence(1e-8, residual=0), "residual_tol"),
        (lambda m: m.set_max_iter(-1), "max_iter"),
        (lambda m: m.set_diis(-1), "DIIS"),
        (lambda m: m.set_mixing(0), "mixing"),
        (lambda m: m.set_eps_default(1), "eps_default"),
        (lambda m: m.set_grid(0), "density grids"),
        (lambda m: m.set_grid(2, rel_cutoff_ry=np.nan), "rel_cutoff"),
        (lambda m: m.set_spin(0, -1), "n_beta"),
        (lambda m: m.set_spin(2**31 - 1, 1), "electron count"),
        (lambda m: m.set_smearing("fermi_dirac", width_ry=np.nan), "smearing width"),
        (lambda m: m.set_smearing("cold"), "supported: none"),
        (lambda m: m.set_k_points(MonkhorstPack((2, 0, 2))), "k mesh"),
        (lambda m: m.set_k_points(KPointList([(0, 0, 0)], [])), "weight"),
        (lambda m: m.set_nonperiodic(False, wrap_products=True), "wrap_products"),
        (lambda m: m.set_dispersion(gpw.D3(cutoff_bohr=0)), "D3 cutoff"),
    ],
)
def test_setters_name_the_refused_parameter(h, call, name):
    with pytest.raises(ValueError, match=name):
        call(GpwDft([h], 80, "PBE"))


def test_vv10_grid_snapshot(h):
    import atomiverse as atv

    frame = hydrogen()
    method = atv.gpw.GpwDft([h], 8, "PBE")
    method.set_max_iter(1)
    method.set_dispersion(atv.gpw.NonlocalCorrelation.vv10)
    assert method.dispersion == atv.gpw.NonlocalCorrelation.vv10
    method.build(frame)
    result = method.calc_energy(frame)
    density = result.vv10_density
    potential = result.vv10_potential
    assert density.shape == potential.shape == tuple(result.vv10_shape)
    assert np.shares_memory(density, result.vv10_density)
    assert np.shares_memory(potential, result.vv10_potential)
    for field in (density, potential):
        assert field.flags.c_contiguous and np.isfinite(field).all()
        with pytest.raises(ValueError, match="read-only"):
            field[0, 0, 0] = 0
    saved = density.copy(), potential.copy()
    method.set_dispersion(atv.gpw.NonlocalCorrelation.rvv10)
    method.build(frame)
    revised = method.calc_energy(frame)
    assert revised.vv10_density is revised.vv10_potential is revised.vv10_shape is None
    assert revised.e_disp != result.e_disp
    np.testing.assert_array_equal(density, saved[0])
    np.testing.assert_array_equal(potential, saved[1])


def test_parameters_read_back(h):
    method = GpwDft([h], 80, "PBE", subgrid_cutoffs_ry=[20])
    assert (method.cutoff_ry, method.subgrid_cutoffs_ry, method.ngrids) == (80, [20], 2)
    assert (method.tol, method.residual_tol, method.max_iter) == (1e-8, 1e-5, 100)
    method.set_convergence(tol=1e-10)
    assert method.residual_tol == pytest.approx(1e-7)
    assert method.k_points.mesh == [1, 1, 1]
    method.set_k_points(KPointList([(0, 0, 0.25)], [2]))
    assert method.k_points.weights == [2]
    assert method.dispersion is None
    method.set_dispersion(gpw.MBD(k_mesh=(2, 2, 2)))
    assert method.dispersion.k_mesh == [2, 2, 2]
    method.set_dispersion(gpw.NonlocalCorrelation.rvv10)
    assert method.dispersion == gpw.NonlocalCorrelation.rvv10
    method.set_dispersion(None)
    assert method.dispersion is None
    method.set_smearing("methfessel_paxton", width_ry=0.03, order=2)
    assert (method.smearing, method.degauss, method.mp_order) == ("methfessel_paxton", 0.03, 2)
    method.set_plus_u([gpw.PlusU(1, 0, 1.0)])
    assert method.plus_u[0].atomic_number == 1
    with pytest.raises(AttributeError):
        method.tol = 1e-3


def test_build_requires_cell_and_mapped_species(h):
    method = GpwDft([h], 80, "PBE")
    skew = hydrogen()
    skew.box = molpy.Box(molpy.core.Cell.matrix([[6.0, 0.1, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]))
    for frame, reason in [
        (hydrogen(box=False), "box"),
        (skew, "orthorhombic"),
        (hydrogen((None, None)), "atomic_number"),
        (hydrogen((8, 1)), "Kind"),
    ]:
        with pytest.raises((RuntimeError, ValueError, IndexError), match=reason):
            method.build(frame)
        assert frame.meta["energy"] == 42.0


def test_rebuild_infers_occupations(h):
    method = GpwDft([h], 80, "PBE")
    frame = hydrogen()
    for call in (method.calc_energy, method.calc_forces, method.calc_stress):
        with pytest.raises(RuntimeError, match="build"):
            call(frame)
    method.build(frame)
    odd = hydrogen((1,))
    with pytest.raises(ValueError, match="changed"):
        method.calc_energy(odd)
    with pytest.raises(ValueError, match="even"):
        method.build(odd)
    with pytest.raises(RuntimeError, match="build"):
        method.calc_forces(frame)


def test_charge_invalidates_occupation_and_reference(h):
    frame = hydrogen()
    method = GpwDft([h], 80, "PBE")
    method.build(frame)
    assert method.calc_energy(frame).converged
    assert method.n_occ == 1
    method.set_charge(-2)
    assert method.charge == -2 and method.n_occ == 0
    with pytest.raises(AttributeError):
        method.charge = 0
    with pytest.raises(RuntimeError, match="converged"):
        method.direct_rpa()
    method.build(frame)
    assert method.n_occ == 2


def test_calc_forces_charged_periodic_h3(h):
    # The 12 Bohr cation is pinned in GpwDft.RunAtFixedDensityChargedPeriodicH3CationIn12BohrCell.
    bohr = 1 / 1.8897261245650618
    xyz = np.array([[4.2, 5.1, 5.3], [5.61, 5.22, 5.46], [7.74, 5.92, 5.05]])
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(12 * bohr)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.ones(3, dtype=np.uint32))
    atoms.insert("mass", np.full(3, 1.008))
    for axis, values in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, values * bohr)
    frame["atoms"] = atoms
    method = GpwDft([h], 600, "PBE")
    method.set_charge(1)
    method.set_grid(1, 60)
    method.set_local_pp_on_grid(False)
    method.set_eps_default(1e-12)
    method.set_convergence(1e-10, residual=1e-10)
    method.set_max_iter(200)
    method.build(frame)
    assert method.charge == 1 and method.n_occ == 1
    forces = method.calc_forces(frame)
    assert forces.shape == (3, 3)
    assert method.last_result.converged
    assert method.last_result.energy_ha == pytest.approx(-1.359751231854113, abs=1e-5)
    assert forces[0, 0] * bohr / 27.211386245988 == pytest.approx(-0.0329358899120635, abs=1e-5)


def test_build_validates_neutral_spin_counts_before_caching(h):
    method = GpwDft([h], 80, "PBE")
    method.set_spin(1, 0)
    atom = hydrogen((1,))
    method.build(atom)
    assert method.calc_energy(atom).mulliken_spin == pytest.approx([1], abs=1e-8)
    with pytest.raises(ValueError, match=r"n_alpha .* n_beta .*valence.*2"):
        method.build(hydrogen())
    with pytest.raises(RuntimeError, match="build"):
        method.calc_energy(atom)


@pytest.mark.parametrize("alpha, beta", [(2, 1), (1, 2)])
def test_run_signed_spin_snapshot(h, alpha, beta):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.ortho([6.35012653104, 5.82094932012, 5.2917721092])
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.ones(3, dtype=np.uint32))
    atoms.insert("mass", np.full(3, 1.008))
    for axis, values in zip("xyz", ([1.2, 2.1, 1.6], [1.1, 1.6, 2.25], [1.0, 1.3, 1.8]), strict=True):
        atoms.insert(axis, np.array(values))
    frame["atoms"] = atoms
    method = GpwDft([h], 80, "PBE")
    method.set_spin(alpha, beta)
    method.set_convergence(1e-10)
    method.set_eps_default(1e-10)
    method.build(frame)
    snapshot = method.calc_energy(frame)
    spin = snapshot.mulliken_spin
    assert snapshot.converged and len(spin) == 3
    assert sum(spin) == pytest.approx(alpha - beta, abs=1e-8)
    with pytest.raises(AttributeError):
        snapshot.mulliken_spin = []
    frame["atoms"]["x"][0] += 0.01
    assert method.calc_energy(frame).mulliken_spin != spin
    assert snapshot.mulliken_spin == spin


def test_run_preserves_forces_and_returns_snapshot(h):
    method = GpwDft([h], 80, "PBEsol")
    frame = hydrogen()
    method.build(frame)
    result = method.calc_energy(frame)
    assert result.mulliken_spin == []
    energy = result.energy_ha
    assert result.converged and result.iterations > 0
    assert frame.meta["energy"] == pytest.approx(energy * 27.211386245988)
    for axis in "xyz":
        np.testing.assert_array_equal(frame["atoms"]["f" + axis], [7.0, 7.0])
    assert method.calc_energy(hydrogen(shift=0.1)).energy_ha != energy
    assert result.energy_ha == energy
    with pytest.raises(AttributeError):
        result.energy_ha = 0


def test_forces_publishes_and_owns_array(h):
    method = GpwDft([h], 80, "PBEsol")
    frame = hydrogen()
    method.build(frame)
    forces = method.calc_forces(frame)
    saved = forces.copy()
    assert forces.shape == (2, 3)
    assert frame.meta["energy"] == pytest.approx(method.last_result.energy_ha * 27.211386245988)
    for i, axis in enumerate("xyz"):
        np.testing.assert_allclose(frame["atoms"]["f" + axis], forces[:, i])
    np.testing.assert_allclose(frame["atoms"]["x"], [2.8, 3.5])
    np.testing.assert_array_equal(frame["atoms"]["mass"], [1.008, 1.008])
    frame["atoms"]["x"][0] += 0.1
    displaced = method.calc_forces(frame)
    snapshot = displaced.copy()
    assert not np.allclose(displaced, saved)
    for i, axis in enumerate("xyz"):
        np.testing.assert_allclose(frame["atoms"]["f" + axis], displaced[:, i])
    frame["atoms"]["x"][0] = 2.8
    np.testing.assert_allclose(method.calc_forces(frame), saved, atol=1e-12, rtol=1e-12)
    replacement = method.calc_forces(hydrogen(shift=0.1))
    assert not np.allclose(replacement, saved)
    np.testing.assert_allclose(replacement, snapshot, atol=1e-12, rtol=1e-12)
    np.testing.assert_array_equal(displaced, snapshot)
    np.testing.assert_array_equal(forces, saved)


def test_forces_weighted_fermi_snapshot(h):
    frame = hydrogen()
    method = GpwDft([h], 80, "PBE")
    points = [(0.25, 0, 0), (-0.25, 0, 0), (0, 0.25, 0.25), (0, -0.25, -0.25)]
    method.set_k_points(KPointList(points, weights=[1, 1, 2, 2]))
    method.set_smearing("fermi_dirac", width_ry=0.2)
    method.set_local_pp_on_grid(False)
    method.build(frame)
    forces = method.calc_forces(frame)
    result = method.last_result
    assert result.converged and result.iterations > 0
    np.testing.assert_allclose(result.k_weights, np.array([1, 1, 2, 2]) / 6)
    occupations = np.array(result.f_k)
    assert np.any((occupations > 1e-5) & (occupations < 2 - 1e-5))
    assert np.dot(result.k_weights, occupations.sum(axis=1)) == pytest.approx(2)
    assert frame.meta["energy"] == pytest.approx(result.energy_ha * 27.211386245988)
    assert forces.shape == (2, 3) and np.isfinite(forces).all()
    for i, axis in enumerate("xyz"):
        np.testing.assert_array_equal(frame["atoms"]["f" + axis], forces[:, i])


def test_stress_publishes_virial_and_owns_array(h):
    frame = hydrogen()
    method = GpwDft([h], 80, "PBEsol")
    method.build(frame)
    sigma = method.calc_stress(frame)
    assert sigma.shape == (6,) and sigma.dtype == np.float64
    assert np.isfinite(sigma).all() and np.any(sigma[:3])
    np.testing.assert_array_equal(sigma[3:], 0)
    saved = sigma.copy()
    frame.meta["stress"] = [42.0] * 6
    frame.meta["energy"] = 42.0
    repeated = method.calc_stress(frame)
    np.testing.assert_allclose(repeated, saved)
    np.testing.assert_allclose(frame.meta["stress"], repeated * frame.box.volume())
    assert frame.meta["energy"] == pytest.approx(method.last_result.energy_ha * 27.211386245988)
    real = hydrogen()
    real.meta["units_style"] = "real"
    np.testing.assert_allclose(method.calc_stress(real), saved)
    kcal_per_mol_per_ev = 23.060547830619
    assert real.meta["energy"] == pytest.approx(frame.meta["energy"] * kcal_per_mol_per_ev)
    np.testing.assert_allclose(real.meta["stress"], np.asarray(frame.meta["stress"]) * kcal_per_mol_per_ev)
    assert not np.allclose(method.calc_stress(hydrogen(shift=0.1)), saved)
    np.testing.assert_array_equal(sigma, saved)


@pytest.mark.parametrize(
    "configure",
    [
        lambda m: m.set_spin(1, 1),
        lambda m: m.set_k_points(MonkhorstPack((1, 2, 1))),
        lambda m: m.set_k_points(KPointList([(0, 0, 0)], [1])),
        lambda m: m.set_smearing("fermi_dirac", width_ry=0.01),
    ],
)
def test_stress_rejects_other_scf_paths(h, configure):
    method = GpwDft([h], 80, "PBE")
    configure(method)
    frame = hydrogen()
    method.build(frame)
    with pytest.raises(ValueError, match="fixed-occupation Gamma RKS"):
        method.calc_stress(frame)
    assert frame.meta["energy"] == 42.0


def test_stress_invalid_cell_and_nonconvergence_do_not_publish(h):
    method = GpwDft([h], 80, "PBE")
    method.set_max_iter(1)
    frame = hydrogen()
    method.build(frame)
    with pytest.raises(ValueError, match="box"):
        method.calc_stress(hydrogen(box=False))
    frame.meta["stress"] = [42.0] * 6
    with pytest.raises(RuntimeError, match="did not converge"):
        method.calc_stress(frame)
    assert frame.meta["energy"] == 42.0
    np.testing.assert_array_equal(frame.meta["stress"], [42.0] * 6)


def test_forces_nonconvergence_does_not_publish(h):
    method = GpwDft([h], 80, "PBE")
    method.set_max_iter(1)
    frame = hydrogen()
    method.build(frame)
    with pytest.raises(RuntimeError, match="did not converge"):
        method.calc_forces(frame)
    assert frame.meta["energy"] == 42.0
    for axis in "xyz":
        np.testing.assert_array_equal(frame["atoms"]["f" + axis], [7.0, 7.0])


@pytest.mark.parametrize("bloch", [False, True])
def test_concurrent_run_and_forces_match_serial(h, bloch):
    def make_method():
        method = GpwDft([h], 80, "PBE")
        method.set_max_iter(20)
        if bloch:
            method.set_k_points(MonkhorstPack((2, 1, 1)))
            method.set_local_pp_on_grid(False)
        return method

    frame = hydrogen()
    method = make_method()
    method.build(frame)
    expected = method.calc_forces(frame)
    energy = method.last_result.energy_ha
    start = Barrier(6, timeout=5)

    def solve(with_forces):
        frame = hydrogen()
        method = make_method()
        method.build(frame)
        start.wait()
        if with_forces:
            forces = method.calc_forces(frame)
            np.testing.assert_allclose(forces, expected, rtol=1e-12, atol=1e-12)
            result = method.last_result
        else:
            result = method.calc_energy(frame)
        assert result.converged
        assert result.energy_ha == pytest.approx(energy, abs=1e-12)

    with ThreadPoolExecutor(max_workers=start.parties) as pool:
        list(pool.map(solve, [False, True] * 9))


@pytest.mark.parametrize("method_type", [GpwDft] + ([gpw.CudaGpwDft] if hasattr(gpw, "CudaGpwDft") else []))
@pytest.mark.parametrize("scale,c6", [(0.75, 5), (0.75e-160, 5e160), (0.75e160, 5e-160)])
def test_run_d2_includes_translated_cutoff_pair(h, method_type, scale, c6):
    from atomiverse.pw import D2

    frame = hydrogen()
    frame.box = molpy.Box.cube(5.0)
    for axis in "yz":
        frame["atoms"][axis][:] = 2.0
    model = D2(scale=scale, cutoff_bohr=1.8897261245650618, elements={1: (c6, 1.9)})
    method = method_type([h], 80, "PBEsol")
    method.set_dispersion(model)
    method.build(frame)
    for origin in (1.0625, 1.3125):
        frame["atoms"]["x"][:] = [origin, origin + 1.0]
        result = method.calc_energy(frame)
        assert result.converged
        assert result.e_disp == pytest.approx(-1.7707651014483483e-6, rel=1e-12)


@pytest.mark.parametrize("method_type", [GpwDft] + ([gpw.CudaGpwDft] if hasattr(gpw, "CudaGpwDft") else []))
def test_run_d2_rejects_frame_overflow(h, method_type):
    from atomiverse.pw import D2

    frame = hydrogen()
    frame["atoms"]["x"][1] = 3.4
    model = D2(scale=1, cutoff_bohr=3, elements={1: (1.6e308, 0.2)})
    method = method_type([h], 80, "PBEsol")
    method.set_dispersion(model)
    method.build(frame)
    with pytest.raises(RuntimeError, match="GPW D2"):
        method.calc_energy(frame)
    assert frame.meta["energy"] == 42.0


@pytest.mark.parametrize("method_type", [GpwDft] + ([gpw.CudaGpwDft] if hasattr(gpw, "CudaGpwDft") else []))
def test_stress_d2_mask_and_dispersion_snapshot(h, method_type):
    """CP2K 2026.2 on and off, in atomic units."""
    from atomiverse.pw import D2

    frame = hydrogen()
    bohr = 1 / 1.8897261245650618
    frame.box = molpy.Box(molpy.core.Cell.matrix(np.diag([12, 11, 10]) * bohr))
    for axis, positions in zip("xyz", ([5.45, 6.55], [5.15, 5.65], [4.4, 4.8]), strict=True):
        frame["atoms"][axis][:] = np.array(positions) * bohr

    def make_method():
        method = method_type([h], 80, "PBEsol")
        method.set_convergence(1e-10, residual=1e-5)
        method.set_eps_default(1e-10)
        method.set_max_iter(200)
        return method

    bare = make_method()
    bare.build(frame)
    off = bare.calc_energy(frame)
    assert off.converged and off.e_disp == 0
    model = D2(scale=0.75, cutoff_bohr=16, elements={1: (5, 1.9)})
    method = make_method()
    method.set_dispersion(model)
    method.set_stress_axes((True, False, False))
    method.build(frame)
    result = method.calc_energy(frame)
    assert result.converged
    assert result.energy_ha == pytest.approx(-1.158402818256711, abs=5e-6)
    assert result.e_disp == pytest.approx(-0.00001771699841, abs=1e-9)
    assert result.energy_ha - off.energy_ha == pytest.approx(result.e_disp, abs=1e-9)
    hartree = 27.211386
    forces = method.calc_forces(frame)
    assert forces[0, 0] * bohr / hartree == pytest.approx(0.201425144514393, abs=5e-5)
    xx, *masked = method.calc_stress(frame)
    assert xx * bohr**3 / hartree == pytest.approx(0.00017636871887680928, abs=5e-5)
    assert masked == [0.0] * 5
    assert method.last_result.e_disp == result.e_disp


@pytest.mark.skipif(not hasattr(gpw, "CudaGpwDft"), reason="CPU build")
def test_devices_agree_on_forces_at_a_tight_residual(h):
    forces = []
    for method_type in (GpwDft, gpw.CudaGpwDft):
        frame = hydrogen()
        method = method_type([h], 80, "PBE")
        method.set_convergence(1e-10, residual=1e-9)
        method.build(frame)
        forces.append(method.calc_forces(frame))
    np.testing.assert_allclose(forces[1], forces[0], rtol=0, atol=1e-7)


def test_spectral_inputs(h):
    from atomiverse.gpw import Bands, Dos, integrate_dos_to

    method = GpwDft([h], 80, "PBE")
    for spectrum in (Bands(), Dos()):
        with pytest.raises(RuntimeError, match="build"):
            spectrum.compute(method, hydrogen())
    with pytest.raises(ValueError, match="size mismatch"):
        integrate_dos_to([0.0, 1.0], [1.0], 0.5)


@pytest.mark.parametrize(
    "call, name",
    [
        (lambda: gpw.Bands().set_n_bands(1), "n_bands"),
        (lambda: gpw.Bands().set_path([(0, 0, 0), (0, 0, np.nan)]), r"kfrac\[1\]"),
        (lambda: gpw.Dos().set_broadening(0), "broadening"),
        (lambda: gpw.Dos().set_energy_axis(1), "n_bins"),
        (lambda: gpw.Dos().set_energy_axis(10, (1, 0)), "window"),
        (lambda: gpw.Dos().set_n_bands(0), "n_bands"),
    ],
)
def test_spectral_setters_refuse_values(call, name):
    with pytest.raises(ValueError, match=name):
        call()


@pytest.mark.parametrize(
    "sampling, z",
    [
        (lambda: MonkhorstPack((1, 1, 2)), [-0.25]),
        (lambda: MonkhorstPack((1, 1, 2), time_reversal=False), [-0.25, 0.25]),
        (lambda: MonkhorstPack((1, 1, 2), gamma_centered=True), [0, 0.5]),
        (lambda: MonkhorstPack((1, 1, 2), gamma_centered=True, time_reversal=False), [0, 0.5]),
        (lambda: KPointList([(0, 0, -0.125), (0, 0, 0.125)], weights=[2, 2]), [-0.125, 0.125]),
    ],
)
def test_mesh_snapshot(h, sampling, z):
    frame = hydrogen()
    method = GpwDft([h], 80, "PBE")
    method.set_k_points(sampling())
    method.build(frame)
    mesh = method.calc_energy(frame)
    np.testing.assert_array_equal(mesh.k_frac, [[0, 0, k] for k in z])
    assert mesh.k_weights == [1 / len(z)] * len(z)


# CP2K 2026.2 Quickstep, H2 as below, DZV-GTH-PADE/GTH-PBE-q1, PBE,
# CORE_PPL ANALYTIC, one grid (320/40 Ry), EPS_DEFAULT 1e-10, EPS_SCF
# 1e-11, full 1x1x1 MP. ENERGY| Total FORCE_EVAL without dispersion.
_BARE_H2_HA = -1.156865373939252


@pytest.mark.parametrize(
    "model, shift",
    [
        # D2 control. Only the intracell pair is inside 2 Bohr. At r = 2 R0
        # the Fermi factor is 1/2 and C6 in Ry Bohr^6 contributes another 1/2.
        (atv.pw.D2(scale=1, cutoff_bohr=2, elements={1: (0.001, np.sqrt(1.62) / 2)}), -0.001 / (4 * 1.62**3)),
        # CP2K Dispersion energy [Ha], dftd3.dat, EPS_CN 1e-6, R_CUTOFF
        # 20 Å, C9 off/on. D3_SCALING 1 1.217 0.722, D3BJ_SCALING 1 0.4289 0.7875 4.4407.
        (gpw.D3(), -0.00003474344972),
        (gpw.D3(three_body=True), -0.00003477810975),
        (gpw.D3(becke_johnson=True), -0.00012473610762),
        (gpw.D3(becke_johnson=True, three_body=True), -0.00012477076765),
        # dftd4 4.3.1 get_dispersion, neutral periodic EEQ, PBE rational
        # damping, s9 = 0/1, pair/triple/CN cutoffs 60/40/30 Bohr.
        (gpw.D4(), -0.000107548546909816),
        (gpw.D4(three_body=True), -0.000107549113931677),
        # Direct 50 Å lattice sums (one cross pair and two half self sums).
        # Tkatchenko & Scheffler PRL 102, 073005 (2009), C6=6.5, R0=3.1, sR=.94, d=20.
        (gpw.TS(), -0.0000684862952932749),
        # Yan et al. PRA 54, 2824 (1996) H-H C6,8,10 = 6.4990267, 124.3991,
        # 3285.828 a.u. with BJ damping a1=.4283, a2=2.469 Å.
        (gpw.XDM(), -0.00019698648064063),
        # libMBD 0.16.0 cmbd_mbd_scs_energy, rsSCS, unit volumes, beta=.83,
        # alpha=4.5, C6=6.5, R0=3.1, cluster and shifted periodic mesh.
        (gpw.MBD(), -0.00015035265138863),
        (gpw.MBD(k_mesh=(2, 2, 2)), -0.000168212819170982),
    ],
)
def test_bands_geometry_dispersion(h, model, shift):
    frame = hydrogen()
    bohr = 1 / 1.8897261245650618
    frame.box = molpy.Box.ortho([12 * bohr, 11 * bohr, 10 * bohr])
    xyz = np.array([[5.45, 5.15, 4.4], [6.55, 5.65, 4.8]])
    for axis, positions in zip("xyz", xyz.T, strict=True):
        frame["atoms"][axis][:] = positions * bohr

    method = atv.gpw.GpwDft([h], 320, "PBE")
    method.set_grid(1)
    method.set_local_pp_on_grid(False)
    method.set_convergence(1e-11, residual=1e-11)
    method.set_eps_default(1e-10)
    method.set_max_iter(200)
    method.set_dispersion(model)
    method.build(frame)
    bands = atv.gpw.Bands()
    points = [(i / 22, 0, 0) for i in range(12)]
    bands.set_path(points)
    bands.set_n_bands(4)
    on = bands.compute(method, frame)
    dispersion = method.last_result.e_disp
    method.set_dispersion(None)
    method.build(frame)
    off = bands.compute(method, frame)
    assert on.scf_converged and off.scf_converged
    assert method.last_result.e_disp == 0
    assert dispersion != 0
    assert on.energy_ha - off.energy_ha == pytest.approx(dispersion, abs=1e-10, rel=0)
    # Resolve even the 5.67e-10 Ha three-body increment in D4.
    assert on.energy_ha - off.energy_ha == pytest.approx(shift, abs=1e-10, rel=0)
    assert off.energy_ha == pytest.approx(_BARE_H2_HA, abs=1e-5, rel=0)
    assert on.energy_ha == pytest.approx(_BARE_H2_HA + shift, abs=1e-5, rel=0)
    np.testing.assert_array_equal(on.kfrac, points)
    np.testing.assert_array_equal(off.kfrac, points)
    levels = np.array(on.eigenvalues_ha)
    assert levels.shape == (12, 4)
    np.testing.assert_allclose(levels, off.eigenvalues_ha, atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        [on.e_vbm_ha, on.e_cbm_ha, on.gap_ha], [off.e_vbm_ha, off.e_cbm_ha, off.gap_ha], atol=1e-10, rtol=0
    )
    # CP2K BAND_STRUCTURE .bs Energy [eV], Gamma-X, NPOINTS 11,
    # ADDED_MOS 3. All four D3 runs gave the same spectrum as the bare cell.
    # Align once on the occupied Gamma level, retaining the dispersion along k.
    ev = np.array(
        [
            [-10.49775227, 3.03716518, 14.79322850, 33.21475760],
            [-10.49774367, 3.03678032, 14.79338685, 33.21420784],
            [-10.49771858, 3.03565695, 14.79384903, 33.21260323],
            [-10.49767902, 3.03388620, 14.79457751, 33.21007407],
            [-10.49762819, 3.03161167, 14.79551317, 33.20682567],
            [-10.49757019, 3.02901777, 14.79658010, 33.20312157],
            [-10.49750973, 3.02631472, 14.79769180, 33.19926207],
            [-10.49745171, 3.02372150, 14.79875821, 33.19555985],
            [-10.49740082, 3.02144812, 14.79969299, 33.19231462],
            [-10.49736120, 3.01967862, 14.80042053, 33.18978891],
            [-10.49733606, 3.01855621, 14.80088199, 33.18818693],
            [-10.49732744, 3.01817171, 14.80104006, 33.18763816],
        ]
    )
    np.testing.assert_allclose(levels - levels[0, 0], (ev - ev[0, 0]) / 27.2113838565563, atol=1e-5, rtol=0)


@pytest.mark.parametrize("grid_local", [True, False])
def test_spectral_mesh_snapshot(h, grid_local):
    from atomiverse.gpw import Bands, Dos

    frame = hydrogen()
    method = GpwDft([h], 80, "PBE")
    method.set_local_pp_on_grid(grid_local)
    method.set_convergence(1e-12, residual=1e-9)
    method.set_k_points(KPointList([(0, 0, 0), (0.25, 0, 0)], weights=[1.0, 3.0]))
    method.build(frame)
    dos = Dos()
    dos.set_k_points(None)
    result = dos.compute(method, frame)
    mesh = method.last_result
    assert result.scf_converged and result.n_kpts == 2
    assert mesh.k_weights == [0.25, 0.75]
    assert mesh.fixed_rks_columns == [1, 1]
    assert len(mesh.eps_k) == 2 and not mesh.eps_k_beta
    with pytest.raises(AttributeError):
        mesh.k_weights = []
    bands = Bands()
    bands.set_n_bands(2)
    bands.set_path([(0, 0, 0)])
    path = bands.compute(method, frame)
    assert path.scf_converged and len(path.eigenvalues_ha[0]) == 2
    assert path.eigenvalues_ha[0] == pytest.approx(mesh.eps_k[0][:2], abs=1e-6)
    dos.set_k_points(MonkhorstPack((2, 2, 2)))
    dos.compute(method, frame)
    assert len(method.last_result.k_weights) == 4
    assert mesh.k_weights == [0.25, 0.75]


@pytest.fixture
def szv_h():
    shell = gpw.GaussianBasisSet(
        1,
        0,
        [1],
        [8.3744350009, 1.8058681460, 0.4852531032, 0.1658235797],
        [[-0.0238943732], [-0.1397943259], [-0.2530970874], [-0.6955307423]],
    )
    return Kind(1, gpw.GaussianBasis(1, "SZV-GTH-PADE", [shell]), PP)


# CP2K 2026.2, Quickstep UKS doublet, GGA_X_PBE + GGA_C_PBE (PW derivatives,
# no smoothing), analytic local GTH, one 100 Ry grid, REL_CUTOFF 40. Explicit
# 1x1x1 Monkhorst-Pack, ATOMIC, ADDED_MOS 1 2, EPS_SCF 1e-10, EPS_DEFAULT,
# EPS_PGF_ORB and EPS_PPNL 1e-12, EPS_FILTER_MATRIX 0. BASIS_SET:2349.
# BAND_STRUCTURE G-X NPOINTS 11, all three Energy [eV] rows / 27.2113838565563
# per point and spin. Table axes: method, spin, point, band. U_MINUS_J in Ha.
@pytest.mark.parametrize(
    "index, projector, u",
    [
        (0, gpw.PlusUProjector.NetMulliken, 0.035),  # MULLIKEN
        (1, gpw.PlusUProjector.GrossMulliken, 0.035),  # MULLIKEN_CHARGES (one s orbital)
        (2, gpw.PlusUProjector.NetMulliken, 0.0),
        (2, None, 0.0),  # omitting DFT_PLUS_U gives identical printed levels
    ],
)
def test_spectral_hubbard_levels(szv_h, index, projector, u):
    bohr = 1 / 1.8897261245650618
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(16 * bohr)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.ones(3, dtype=np.uint32))
    atoms.insert("x", np.array([3, 4.5, 10]) * bohr)
    for axis in "yz":
        atoms.insert(axis, np.full(3, 8 * bohr))
    frame["atoms"] = atoms
    method = GpwDft([szv_h], 100, "PBE")
    method.set_spin(2, 1)
    method.set_grid(1, 40)
    method.set_local_pp_on_grid(False)
    method.set_eps_default(1e-12)
    method.set_convergence(1e-10, 1e-10)
    method.set_max_iter(200)
    if projector is not None:
        method.set_plus_u([gpw.PlusU(1, 0, u * 27.211386245988, projector)])
    method.build(frame)
    bands = gpw.Bands()
    bands.set_n_bands(3)
    bands.set_path([(i / 22, 0, 0) for i in range(12)])
    path = bands.compute(method, frame)
    assert path.scf_converged and path.nspin == 2
    ref = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/gpw_u_bands.npy")[index]
    levels = np.array([path.eigenvalues_ha, path.eigenvalues_beta_ha])
    vbm = max(ref[0, :, 1].max(), ref[1, :, 0].max())
    gap = min(ref[0, :, 2].min(), ref[1, :, 1].min()) - vbm
    assert path.gap_ha > 0
    assert path.gap_ha == pytest.approx(gap, abs=2e-5)
    np.testing.assert_allclose(levels - path.e_vbm_ha, ref - vbm, atol=1e-5, rtol=0)
    for spin, n in enumerate((2, 1)):
        spin_gap = levels[spin, :, n].min() - levels[spin, :, n - 1].max()
        assert spin_gap == pytest.approx(ref[spin, :, n].min() - ref[spin, :, n - 1].max(), abs=2e-5)


@pytest.mark.parametrize("shift", [0.0, 0.02])
def test_spectral_gross_gamma_preserves_opposite_moments(h, shift):
    frame = hydrogen()
    frame["atoms"]["x"][:] = [1.5, 4.5]
    for axis in "yz":
        frame["atoms"][axis][:] = 3.0
    method = gpw.GpwDft([h], 60, "PADE")
    method.set_spin(1, 1, atom_guess=[1.0, -1.0])
    method.set_level_shift(shift)
    method.set_max_iter(150)
    method.set_convergence(1e-10, 1e-9)
    method.set_plus_u([gpw.PlusU(1, 0, 1.0, gpw.PlusUProjector.GrossMulliken)])
    method.build(frame)
    reference = method.calc_energy(frame)
    assert reference.converged
    # Translating by half a cell interchanges the two opposite spins.
    a, b = reference.mulliken_spin
    assert a > 0.5 and a == pytest.approx(-b, abs=1e-9, rel=0)
    bands = gpw.Bands()
    bands.set_n_bands(4)
    bands.set_path([(0, 0, 0), (0.25, 0, 0)])
    path = bands.compute(method, frame)
    assert path.scf_converged
    assert path.energy_ha == pytest.approx(reference.energy_ha, abs=1e-10, rel=0)
    np.testing.assert_allclose(method.last_result.mulliken_spin, [a, b], atol=1e-9, rtol=0)
    np.testing.assert_allclose(path.eigenvalues_ha, path.eigenvalues_beta_ha, atol=1e-8, rtol=0)


@pytest.mark.parametrize("projector", [gpw.PlusUProjector.NetMulliken, gpw.PlusUProjector.GrossMulliken])
def test_spectral_hubbard_path_preserves_reference(h, szv_h, projector):
    frame = hydrogen()
    kind = szv_h if projector == gpw.PlusUProjector.NetMulliken else h
    method = GpwDft([kind], 60, "PADE")
    method.set_local_pp_on_grid(False)
    method.set_convergence(1e-10, 1e-9)
    method.set_max_iter(150)
    method.set_plus_u([gpw.PlusU(1, 0, 1.0, projector)])
    gamma = (0, 0, 0)
    q = (0.25, 0, 0)
    if projector == gpw.PlusUProjector.NetMulliken:
        method.set_spin(1, 1)
    else:
        method.set_k_points(KPointList([gamma, q, q], weights=[2, 1, 1]))
    method.build(frame)
    bands = gpw.Bands()
    bands.set_n_bands(4)
    bands.set_path([gamma, q])
    first = bands.compute(method, frame)
    mesh = method.last_result
    assert first.scf_converged
    if projector == gpw.PlusUProjector.GrossMulliken:
        assert mesh.k_weights == [0.5, 0.25, 0.25]
        np.testing.assert_allclose(first.eigenvalues_ha, mesh.eps_k[:2], atol=1e-8, rtol=0)
    else:
        assert len(mesh.mulliken_spin) == 2
    bands.set_path([q, (0.5, 0, 0), gamma, q])
    second = bands.compute(method, frame)
    assert second.scf_converged
    assert second.energy_ha == pytest.approx(first.energy_ha, abs=1e-10)
    assert method.last_result.k_frac == mesh.k_frac
    assert method.last_result.k_weights == mesh.k_weights
    assert method.last_result.mulliken_spin == pytest.approx(mesh.mulliken_spin, abs=1e-9)
    for attr in ("eigenvalues_ha", "eigenvalues_beta_ha")[: first.nspin]:
        np.testing.assert_allclose(
            np.array(getattr(second, attr))[[2, 0, 3]], np.array(getattr(first, attr))[[0, 1, 1]], atol=1e-9, rtol=0
        )


def test_integrate_dos_to_uneven_grid():
    from atomiverse.gpw import integrate_dos_to

    assert integrate_dos_to([0, 1, 3], [0, 2, 6], 3) == 9
    assert integrate_dos_to([0, 1, 3], [0, 2, 6], 2) == 4
    for end in (1, 0, np.nan, np.inf):
        with pytest.raises(ValueError, match="strictly increasing"):
            integrate_dos_to([0, 1, end], [0, 2, 6], 0.5)


@pytest.mark.parametrize("polarized", [False, True])
def test_occupied_only_spectral_edges(h, polarized):
    from atomiverse.gpw import Bands, Dos

    frame = hydrogen()
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.ones(4, dtype=np.uint32))
    atoms.insert("mass", np.full(4, 1.008))
    for axis, values in zip("xyz", ([1, 1.75, 4, 4.75], [1, 1, 4, 4], [2, 2, 2, 2]), strict=True):
        atoms.insert(axis, np.array(values, dtype=float))
    frame["atoms"] = atoms
    points = [(0, 0, 0), (0.25, 0, 0)]
    method = GpwDft([h], 80, "PBE")
    method.set_k_points(KPointList(points, weights=[1, 1]))
    if polarized:
        method.set_spin(2, 2)
    method.build(frame)
    bands = Bands()
    bands.set_path(points)
    bands.set_n_bands(2)
    path = bands.compute(method, frame)
    assert path.scf_converged
    rows = path.eigenvalues_ha + path.eigenvalues_beta_ha
    index = max(range(len(rows)), key=lambda i: rows[i][1])
    assert path.e_vbm_ha == rows[index][1]
    assert (path.vbm_k, path.vbm_band) == (index % len(points), 1)
    assert (path.cbm_k, path.cbm_band) == (-1, -1)
    dos = Dos()
    dos.set_k_points(None)
    dos.set_n_bands(2)
    mesh = dos.compute(method, frame)
    assert mesh.scf_converged
    levels = method.last_result.eps_k + method.last_result.eps_k_beta
    assert mesh.e_vbm_ha == max(row[1] for row in levels)
    for result in (path, mesh):
        assert result.e_cbm_ha == result.e_vbm_ha
        assert result.gap_ha == 0


def periodic_hydrogen(xyz, box):
    bohr = 1 / 1.8897261245650618
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box(molpy.core.Cell.matrix(np.diag(box) * bohr))
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.ones(len(xyz), dtype=np.uint32))
    atoms.insert("mass", np.full(len(xyz), 1.008))
    for axis, positions in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, positions * bohr)
    frame["atoms"] = atoms
    return frame


# PySCF 2.15.1, periodic KRKS/KUKS PBE, DZV-GTH-PADE contractions from
# BASIS_SET, GTH-PBE-q1, 8 Bohr cube, 45^3 FFTDF, exxdiv=None. Same
# positions (Bohr), thresholds, fixed occupations and full k meshes below.
# e_tot, e_corr_os, e_corr_ss and minimum direct gaps by spin [Ha].
# KMP2.kernel with KS energies, no frozen orbitals. For KUKS, k2gamma
# without refitting, UMP2.kernel with FFTDF integrals on (45*K,45,45),
# then divide both correlation components by K.
@pytest.mark.parametrize(
    "n, nk, energy, os, ss, gaps",
    [
        (4, 0, -2.33005727373046, -0.05174107477900, -0.00024740355945, ()),
        (4, 1, -2.33005727373046, -0.05174107477900, -0.00024740355945, (0.4499291526,)),
        (4, 3, -2.32629270128148, -0.05769520582463, -0.00042988143963, (0.4301231380,)),
        (3, 0, -1.66923047925199, -0.02654115171777, -0.00005670430368, ()),
        (3, 1, -1.66923047925199, -0.02654115171777, -0.00005670430368, (0.3890996500, 0.3519276018)),
        (3, 3, -1.66510447981826, -0.02999501305868, -0.00022807556160, (0.3504659243, 0.3338155513)),
    ],
)
def test_mp2_periodic_hydrogen(h, n, nk, energy, os, ss, gaps):
    xyz = np.array([[2, 2, 2], [3.3, 2.4, 2.2], [5.2, 5.1, 4.7], [6.3, 5.6, 5.1]])[:n]
    frame = periodic_hydrogen(xyz, [8, 8, 8])
    method = GpwDft([h], 320, "PBE")
    if n == 3:
        method.set_spin(2, 1)
    if nk:
        points = [(0, 0, 0), (1 / 3, 0, 0), (-1 / 3, 0, 0)]
        method.set_k_points(KPointList(points[:nk], weights=[1] * nk))
    method.set_convergence(1e-10, residual=1e-10)
    method.set_eps_default(1e-11)
    method.set_max_iter(200)
    method.build(frame)
    scf = method.calc_energy(frame)
    assert scf.converged
    if n == 3:
        assert (method.n_alpha, method.n_beta) == (2, 1)
    else:
        assert method.n_occ == 2
    for levels, occ, gap in zip((scf.eps_k, scf.eps_k_beta), (2, 1), gaps, strict=False):
        assert np.shape(levels) == (nk, 2 * n)
        assert min(row[occ] - row[occ - 1] for row in levels) == pytest.approx(gap, abs=1e-5)
    result = method.mp2()
    assert result.ri and result.n_kpts == nk
    assert (result.n_occ, result.n_virt) == ((3, 9) if n == 3 else (2, 6))
    assert result.e_scf == scf.energy_ha
    assert result.e_scf == pytest.approx(energy, abs=1e-5)
    assert result.e_corr_os == pytest.approx(os, abs=1e-5)
    assert result.e_corr_ss == pytest.approx(ss, abs=1e-5)
    assert result.e_corr == pytest.approx(os + ss, abs=1e-5)
    assert result.e_total == pytest.approx(energy + os + ss, abs=1e-5)
    if nk:
        with pytest.raises(ValueError, match="ri = true"):
            method.mp2(ri=False)
    if not nk:
        assert method.mp2(max_virt=1).n_virt == (2 if n == 3 else 1)
        for x, y in [(1, 0), (0, 1), (0, 0), (1.2, 1 / 3)]:
            scaled = method.mp2(os_scale=x, ss_scale=y)
            assert scaled.e_corr_os == pytest.approx(result.e_corr_os, abs=1e-12)
            assert scaled.e_corr_ss == pytest.approx(result.e_corr_ss, abs=1e-12)
            assert scaled.e_corr == pytest.approx(x * result.e_corr_os + y * result.e_corr_ss, abs=1e-12)
            assert scaled.e_corr == pytest.approx(x * os + y * ss, abs=1e-5)
            assert scaled.e_total == pytest.approx(energy + x * os + y * ss, abs=1e-5)


def test_mp2_snapshot_and_scales(h):
    frame = hydrogen()
    method = GpwDft([h], 80, "PBE")
    with pytest.raises(RuntimeError, match="build"):
        method.mp2()
    method.build(frame)
    with pytest.raises(RuntimeError, match="converged"):
        method.mp2()
    scf = method.calc_energy(frame)
    assert scf.converged
    energy = frame.meta["energy"]
    result = method.mp2()
    assert isinstance(result, gpw.GpwMp2Result)
    assert result.ri and result.n_kpts == 0
    assert (result.n_occ, result.n_virt) == (1, 3)
    assert result.e_scf == scf.energy_ha
    assert result.e_corr < 0
    saved = result.e_total
    with pytest.raises(AttributeError):
        result.e_corr = 0
    direct = method.mp2(ri=False)
    assert not direct.ri
    assert direct.e_corr == pytest.approx(result.e_corr, abs=1e-12, rel=1e-12)
    assert method.mp2(max_virt=1).n_virt == 1
    assert method.mp2(os_scale=0, ss_scale=0).e_total == result.e_scf
    assert frame.meta["energy"] == energy
    frame["atoms"]["x"][0] += 0.02
    assert method.calc_energy(frame).converged
    assert method.mp2().e_total != saved
    del method
    assert result.e_total == saved


def test_mp2_rejects_invalid_parameters(h):
    frame = hydrogen()
    method = GpwDft([h], 80, "PBE")
    method.build(frame)
    for value in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="finite"):
            method.mp2(os_scale=value)
        with pytest.raises(ValueError, match="finite"):
            method.mp2(ss_scale=value)
    for cap in (0, -1):
        with pytest.raises(ValueError, match="max_virt"):
            method.mp2(max_virt=cap)
    method.set_orbital_transformation(True)
    method.build(frame)
    with pytest.raises(ValueError, match="OT"):
        method.mp2()


def test_mp2_requires_current_reference(h):
    frame = hydrogen()
    method = GpwDft([h], 80, "PBE")
    method.build(frame)
    assert method.calc_energy(frame).converged
    method.set_eps_default(1e-10)
    method.set_max_iter(1)
    with pytest.raises(RuntimeError, match="converged"):
        method.mp2()
    frame.box = molpy.Box.cube(7.0)
    method.build(frame)
    with pytest.raises(RuntimeError, match="converged"):
        method.mp2()
    assert not method.calc_energy(frame).converged
    with pytest.raises(RuntimeError, match="converged"):
        method.mp2()
    method.set_max_iter(200)
    assert method.calc_energy(frame).converged
    frame["atoms"]["atomic_number"][0] = 8
    with pytest.raises(ValueError, match="Atomic numbers changed"):
        method.calc_energy(frame)
    with pytest.raises(RuntimeError, match="converged"):
        method.mp2()
    frame["atoms"]["atomic_number"][0] = 1
    assert method.calc_energy(frame).converged
    assert method.mp2().e_corr < 0
    for axis in "xyz":
        frame["atoms"][axis][1] = frame["atoms"][axis][0]
    with pytest.raises(ValueError, match="coincident charged sites"):
        method.calc_energy(frame)
    with pytest.raises(RuntimeError, match="converged"):
        method.mp2()


@pytest.mark.parametrize(
    "extra, e_scf, e_corr",
    [
        ([], -1.15686521522302, -0.03903990480608),
        ([[1.2, 1.4, 1.5], [2.5, 1.6, 1.9]], -2.31783875343050, -0.07963231208635),
    ],
)
def test_direct_rpa_periodic_hydrogen(h, extra, e_scf, e_corr):
    # CP2K 2026.2 rev 9e9476c, Quickstep PBE, DZV-GTH-PADE/GTH-PBE-q1.
    # Total energy and RI-RPA energy, Γ, CORE_PPL GRID, 320 Ry throughout.
    # Coulomb metric, RI_63_7_7_7_0_0_0_0_4.6e-07, 32 Clenshaw-Curtis nodes.
    xyz = np.array([[5.45, 5.15, 4.4], [6.55, 5.65, 4.8], *extra])
    frame = periodic_hydrogen(xyz, [12, 11, 10])
    method = GpwDft([h], 320, "PBE")
    method.set_convergence(1e-11, residual=1e-11)
    method.set_eps_default(1e-10)
    method.set_max_iter(200)
    method.build(frame)
    assert method.calc_energy(frame).converged
    result = method.direct_rpa()
    occupied = len(xyz) // 2
    assert (result.n_occ, result.n_virt) == (occupied, 3 * occupied)
    assert result.e_scf == pytest.approx(e_scf, abs=5e-6)
    assert result.e_corr == pytest.approx(e_corr, abs=1e-5)
    assert result.e_total == pytest.approx(result.e_scf + result.e_corr, abs=1e-12)


def test_direct_rpa_snapshot(h):
    frame = hydrogen()
    method = GpwDft([h], 80, "PBE")
    with pytest.raises(RuntimeError, match="build"):
        method.direct_rpa()
    method.build(frame)
    with pytest.raises(RuntimeError, match="converged"):
        method.direct_rpa()
    scf = method.calc_energy(frame)
    result = method.direct_rpa()
    roots = result.omega_ha
    assert (result.n_occ, result.n_virt, result.n_kpts) == (1, 3, 0)
    assert result.ri and len(roots) == 3 and min(roots) > 0
    assert roots == sorted(roots)
    assert result.e_scf == scf.energy_ha
    assert result.e_corr == pytest.approx((sum(roots) - result.tr_A) / 2, abs=1e-12)
    assert result.e_total == pytest.approx(result.e_scf + result.e_corr, abs=1e-12)
    with pytest.raises(AttributeError):
        result.e_corr = 0
    frame["atoms"]["x"][0] += 0.01
    assert method.calc_energy(frame).converged
    assert method.direct_rpa().omega_ha != roots
    assert result.omega_ha == roots
    frame.box = molpy.Box.cube(7.0)
    method.build(frame)
    with pytest.raises(RuntimeError, match="converged"):
        method.direct_rpa()
    assert method.calc_energy(frame).converged
    assert method.direct_rpa().omega_ha != roots


def test_direct_rpa_rejects_unconverged_reference(h):
    method = GpwDft([h], 80, "PBE")
    method.set_max_iter(1)
    frame = hydrogen()
    method.build(frame)
    assert not method.calc_energy(frame).converged
    with pytest.raises(RuntimeError, match="converged"):
        method.direct_rpa()


def test_direct_rpa_rejects_failed_cell_change(h):
    frame = hydrogen()
    method = GpwDft([h], 80, "PBE")
    method.build(frame)
    assert method.calc_energy(frame).converged
    frame.box = molpy.Box.cube(8.0)
    frame["atoms"]["atomic_number"][0] = 8
    with pytest.raises(ValueError, match="Atomic numbers changed"):
        method.calc_energy(frame)
    with pytest.raises(RuntimeError, match="converged"):
        method.direct_rpa()
    frame["atoms"]["atomic_number"][0] = 1
    assert method.calc_energy(frame).converged
    assert method.direct_rpa().e_corr < 0
    frame.box = molpy.Box.cube(7.0)
    for axis in "xyz":
        frame["atoms"][axis][1] = frame["atoms"][axis][0]
    with pytest.raises(ValueError, match="coincident charged sites"):
        method.calc_energy(frame)
    with pytest.raises(RuntimeError, match="converged"):
        method.direct_rpa()


@pytest.mark.parametrize("correlation", ["direct_rpa", "mp2"])
def test_correlation_rejects_smearing(h, correlation):
    frame = hydrogen()
    method = GpwDft([h], 80, "PBE")
    method.set_k_points(KPointList([(0, 0, 0)], weights=[1.0]))
    method.set_smearing("fermi_dirac", width_ry=0.5)
    method.build(frame)
    result = method.calc_energy(frame)
    assert result.converged and 0 < result.f_k[0][0] < 2
    with pytest.raises(ValueError, match="fixed occupations"):
        getattr(method, correlation)()


def test_isolated_multigrid(h):
    """The coarse grid level holds only what it resolves: same energy [eV]."""
    energy = {}
    for grids in (1, 2):
        method = GpwDft([h], 80, "PBE")
        method.set_nonperiodic(True)
        method.set_grid(grids, rel_cutoff_ry=60)
        frame = hydrogen()
        method.build(frame)
        method.calc_energy(frame)
        energy[grids] = frame.meta["energy"]
    assert energy[2] == pytest.approx(energy[1], abs=1e-5)


def test_kind_accepts_names_and_values_independently(h):
    exps = [1.0, 0.5]
    coef = [[1, 0], [0, 1]]
    coupling = [[0.25]]
    shell = gpw.GaussianBasisSet(1, 0, [1, 1], exps, coef)
    channel = gpw.GthNonlocalChannel(0, 0.35, coupling)
    basis = gpw.GaussianBasis(1, BASIS, [shell])
    potential = gpw.GthPotential(1, PP, 1, 0.2, [], [channel])
    exps.clear()
    coef[0][0] = 5
    coupling[0][0] = 3
    assert (shell.nexp, shell.ncoef, shell.lmax) == (2, 2, 1)
    assert channel.nproj == 1
    assert h.basis.name == BASIS and h.potential.name == PP
    assert Kind(1, basis, PP).basis.sets[0].coef == [[1, 0], [0, 1]]
    assert Kind(1, BASIS, potential).potential.channels[0].h == [[0.25]]
    kind = Kind(1, basis, potential)
    kind.basis.sets[0].exps.clear()
    assert kind.basis.sets[0].exps == [1, 0.5]
    with pytest.raises(AttributeError):
        kind.potential.rloc = 1


def test_kind_rejects_inconsistent_species(h):
    with pytest.raises(ValueError, match="element"):
        Kind(1, gpw.GaussianBasis(2, "wrong", h.basis.sets), PP)
    with pytest.raises(ValueError, match="element"):
        Kind(1, BASIS, gpw.GthPotential(2, "wrong", 1, 0.2, [], []))
    with pytest.raises(ValueError, match="atomic_number"):
        gpw.GaussianBasis(257, "wrong", [])
    with pytest.raises(ValueError, match="atomic_number"):
        gpw.GthPotential(257, "wrong", 1, 0.2, [], [])


@pytest.mark.parametrize(
    "lmin,counts,coef",
    [
        (-1, [1], [[1], [1]]),
        (6, [1, 1], [[1, 1], [1, 1]]),
        (0, [], [[], []]),
        (0, [-1], [[], []]),
        (0, [0], [[], []]),
        (0, [2], [[1], [1, 1, 1]]),
        (0, [1], [[1]]),
        (0, [2**31 - 1, 1], [[1], [1]]),
    ],
)
def test_basis_set_rejects_invalid_shape(lmin, counts, coef):
    with pytest.raises(ValueError, match=r"shell|columns"):
        gpw.GaussianBasisSet(1, lmin, counts, [1, 2], coef)


@pytest.mark.parametrize("matrix", [[[1, 2]], [[1, 2], [1]], [[1], [1, 2, 3]]])
def test_channel_rejects_invalid_shape(matrix):
    with pytest.raises(ValueError, match="columns"):
        gpw.GthNonlocalChannel(0, 0.2, matrix)


@pytest.mark.parametrize("exponent,weight", [(0, 1), (-1, 1), (np.nan, 1), (1, np.inf), (1, 0)])
def test_kind_rejects_invalid_contraction(exponent, weight):
    shell = gpw.GaussianBasisSet(1, 0, [1], [exponent], [[weight]])
    with pytest.raises(ValueError, match=r"exponent|contraction"):
        Kind(1, gpw.GaussianBasis(1, "invalid", [shell]), PP)


def test_kind_rejects_invalid_potential():
    channel = gpw.GthNonlocalChannel
    active = channel(0, 0.35, [[0.2]])
    for zion, rloc, cloc, channels in [
        (0, 0.2, [], []),
        (2, 0.2, [], []),
        (1, 0, [], []),
        (1, np.nan, [], []),
        (1, 0.2, [np.inf], []),
        (1, 0.2, [], [active, active]),
        (1, 0.2, [], [channel(1, 0, []), active]),
        (1, 0.2, [], [channel(7, 0.35, [[1]])]),
        (1, 0.2, [], [channel(0, 0, [[1]])]),
        (1, 0.2, [], [channel(0, 0.35, [[np.nan]])]),
        (1, 0.2, [], [channel(0, 0.35, [[1, 0], [1, 1]])]),
    ]:
        with pytest.raises(ValueError, match=r"zion|rloc|polynomial|projector|h must"):
            Kind(1, BASIS, gpw.GthPotential(1, "invalid", zion, rloc, cloc, channels))


def custom_hydrogen(coefficient, h12):
    orbitals = gpw.GaussianBasisSet(
        1,
        0,
        [2],
        [8.3744350009, 1.8058681460, 0.4852531032, 0.1658235797],
        [[-0.0238943732, 0], [coefficient, 0], [-0.2530970874, 0], [-0.6955307423, 1]],
    )
    basis = gpw.GaussianBasis(1, "custom", [orbitals])
    channel = gpw.GthNonlocalChannel(0, 0.35, [[0.20, h12], [h12, 0.10]])
    potential = gpw.GthPotential(1, "custom", 1, 0.2, [-4.17890044, 0.72446331], [channel])
    return Kind(1, basis, potential)


# CP2K 2026.2 Quickstep ENERGY_FORCE, periodic singlet, Gamma, PBE, CORE_PPL ANALYTIC.
# Inline &BASIS (1 set, 1 0 0 4 2) and &POTENTIAL (GTH, one s channel) as above.
# CORE guess, standard diagonalization, ADDED_MOS -1, EPS_SCF 1e-10, EPS_DEFAULT 1e-12.
# One 400 Ry grid (80 x 72 x 64), REL_CUTOFF 40. ENERGY| Total FORCE_EVAL [Ha]
# and FORCES| rows 1 and 2 [Ha/Bohr]. Vary the primitive weight, then only h12=h21.
@pytest.mark.parametrize(
    "coefficient,h12,energy,forces",
    [
        (
            -0.1397943259,
            0.025,
            -0.878567899138599,
            [
                [-0.220405444010458, -0.100222983474761, -0.0802723169305863],
                [0.220405446019137, 0.100223256052757, 0.0802721916478502],
            ],
        ),
        (
            -0.185,
            0.025,
            -0.876198273606582,
            [
                [-0.219681143057700, -0.0998966698923837, -0.0800177840359690],
                [0.219681144128645, 0.0998967790910623, 0.0800176707578766],
            ],
        ),
        (
            -0.185,
            -0.075,
            -1.035880701147471,
            [
                [-0.123999950386005, -0.0563945024168925, -0.0451879641968005],
                [0.123999951764538, 0.0563947720312177, 0.0451878388179084],
            ],
        ),
    ],
)
def test_calc_forces_explicit_kind(coefficient, h12, energy, forces):
    frame = hydrogen()
    bohr = 1 / 1.8897261245650618
    frame.box = molpy.Box(molpy.core.Cell.matrix(np.diag([12, 11, 10]) * bohr))
    for axis, positions in zip("xyz", ([5.45, 6.55], [5.15, 5.65], [4.4, 4.8]), strict=True):
        frame["atoms"][axis][:] = np.array(positions) * bohr
    method = GpwDft([custom_hydrogen(coefficient, h12)], 400, "PBE")
    method.set_grid(1, 40)
    method.set_local_pp_on_grid(False)
    method.set_eps_default(1e-12)
    method.set_convergence(1e-10, residual=1e-10)
    method.set_max_iter(200)
    method.build(frame)
    actual = method.calc_forces(frame) * bohr / 27.211386245988
    assert method.last_result.converged
    assert method.last_result.energy_ha == pytest.approx(energy, abs=3e-6, rel=0)
    np.testing.assert_allclose(actual, forces, atol=1e-5, rtol=0)


class TestPeriodicWannier:
    def test_parameters(self):
        w = atv.gpw.PeriodicWannier()
        assert w.projection == (1.0, [])
        w.set_k_points(atv.gpw.MonkhorstPack((3, 2, 2), time_reversal=False))
        w.set_projection(0.8, [[1, 2, 3]])
        w.set_convergence(1e-9)
        w.set_max_iter(1000)
        w.set_step(0.25)
        assert w.k_points.mesh == [3, 2, 2]
        assert w.projection == (0.8, [[1, 2, 3]])
        assert (w.tol, w.max_iter, w.step) == (1e-9, 1000, 0.25)
        with pytest.raises(AttributeError):
            w.step = 0.75
        with pytest.raises(ValueError, match="time_reversal"):
            w.set_k_points(atv.gpw.MonkhorstPack((2, 2, 2), time_reversal=True))
        with pytest.raises(ValueError, match="at least 2"):
            w.set_k_points(atv.gpw.MonkhorstPack((2, 2, 1), time_reversal=False))
        with pytest.raises(ValueError, match="alpha_ang"):
            w.set_projection(None, [[1, 2, 3]])
        with pytest.raises(ValueError, match="finite"):
            w.set_projection(1, [[np.inf, 2, 3]])
        with pytest.raises(ValueError, match="max_iter"):
            w.set_max_iter(-1)
        with pytest.raises(ValueError, match="step"):
            w.set_step(0)
        with pytest.raises(ValueError, match="tol"):
            w.set_convergence(np.nan)
        assert w.projection == (0.8, [[1, 2, 3]])
        w.set_projection(None)
        assert w.projection is None

    def test_compute_isolated_manifold(self, h):
        frame = hydrogen()
        method = atv.gpw.GpwDft([h], 400, "PBE")
        method.set_grid(1, 40)
        method.set_eps_default(1e-12)
        method.set_local_pp_on_grid(False)
        method.set_convergence(1e-10, 1e-10)
        method.set_max_iter(200)
        method.set_spin(1, 1)
        method.build(frame)
        w = atv.gpw.PeriodicWannier()
        w.set_k_points(atv.gpw.MonkhorstPack((2, 2, 2), gamma_centered=False, time_reversal=False))
        w.set_convergence(1e-9)
        w.set_max_iter(1000)
        w.set_projection(1.0, [[3.15, 2.85, 2.45]])
        r = w.compute(method, frame)
        assert r.energy_ha == method.last_result.energy_ha
        assert sorted(map(tuple, method.last_result.k_frac)) == list(product([-0.25, 0.25], repeat=3))
        assert method.last_result.k_weights == [0.125] * 8
        del method, frame, w
        assert isinstance(r, atv.gpw.PeriodicWannierResult)
        assert r.scf_converged and r.converged
        assert (r.n_wann_up, r.n_wann_dn, r.spin) == (1, 1, [0, 1])
        assert r.n_wann == len(r.centers) == len(r.spreads) == 2
        assert np.shape(r.centers) == (2, 3)
        assert r.total_spread == pytest.approx(2 * 0.735172738, abs=1e-4)
        with pytest.raises(AttributeError):
            r.total_spread = 0

    def test_compute_rejects_smearing_and_failed_scf(self, h):
        frame = hydrogen()
        method = atv.gpw.GpwDft([h], 60, "PBE")
        method.set_max_iter(1)
        method.build(frame)
        w = atv.gpw.PeriodicWannier()
        w.set_projection(None)
        with pytest.raises(RuntimeError, match="SCF did not converge"):
            w.compute(method, frame)
        method.set_smearing("fermi_dirac", width_ry=0.01)
        with pytest.raises(ValueError, match="smearing"):
            w.compute(method, frame)

    def test_compute_rejects_overlap_without_smearing(self, h):
        frame = hydrogen()
        frame.box = molpy.Box.cube(2)
        atoms = molpy.Block()
        for axis, values in zip("xyz", [[0.5, 1.5], [1.0, 1.0], [1.0, 1.0]], strict=True):
            atoms.insert(axis, np.array(values))
        atoms.insert("atomic_number", np.ones(2, dtype=np.uint32))
        frame["atoms"] = atoms
        method = atv.gpw.GpwDft([h], 100, "PBE")
        method.set_grid(1, 40)
        method.set_local_pp_on_grid(False)
        method.set_eps_default(1e-12)
        method.set_convergence(1e-7, 1e-6)
        method.build(frame)
        w = atv.gpw.PeriodicWannier()
        w.set_projection(None)
        w.set_k_points(atv.gpw.MonkhorstPack((7, 4, 4), gamma_centered=False, time_reversal=False))
        with pytest.raises(ValueError, match="indirect gap"):
            w.compute(method, frame)
        assert method.last_result.converged
        levels = method.last_result.eps_k
        assert max(row[0] for row in levels) > min(row[1] for row in levels)
