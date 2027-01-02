"""NDDO orbital energies and occupations."""

from __future__ import annotations

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless
from _precision import narrowed

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
from _semiempirical import _BOX_MOPAC, _c2v_water_coords, _gfn_frame, _make_h2_frame, _make_water_frame
from atomiverse._binding import _cpp


@pytest.mark.parametrize("name", ["AM1", "RM1", "MNDO", "PM3"])
def test_nddo_mounted_neighbors_follow_the_geometry(name):
    frame = _make_h2_frame(0.74)
    method = getattr(atv.semiempirical, name)()
    with pytest.raises(RuntimeError, match="NeighborList"):
        atv.Evaluate(units="metal").set_evaluator(method).run(frame)

    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(0.8, 0.3))
    driver.set_evaluator(method).run(frame)
    assert method.last_result().converged
    # Still in the skin, outside the supported cutoff.
    frame["atoms"]["z"][1] = 0.9
    with pytest.raises(RuntimeError, match="NeighborList"):
        driver.run(frame)
    frame["atoms"]["z"][1] = 0.76
    driver.run(frame)
    assert method.last_result().converged


class TestNddoOrbitals:
    _NDDO_DEVICES = ("cpu", "cuda") if hasattr(_cpp, "_CudaAM1") and _cpp._cuda_precision == "double" else ("cpu",)

    @pytest.mark.parametrize("name", ["AM1", "RM1", "MNDO", "PM3"])
    @pytest.mark.parametrize("device", _NDDO_DEVICES)
    def test_restricted_snapshots_keep_ev_and_own_their_arrays(self, name, device):
        def hydrogen(length):
            frame = _make_h2_frame(length)
            if device == "cuda":
                frame.box = None
            return frame

        method = getattr(atv.semiempirical, name)(device=device)
        result = method.calc_energy(hydrogen(0.74))
        levels = result.orbital_energies_ev
        assert levels.shape == (2,)
        assert result.homo_lumo_gap_ev == levels[1] - levels[0]
        np.testing.assert_array_equal(result.occupations, [2, 0])
        density_shape = (2, 2) if device == "cpu" else (0, 0)
        assert result.density_matrix.shape == density_shape
        assert result.alpha_density_matrix.shape == result.beta_density_matrix.shape == (0, 0)
        for field in ("orbital_energies_ev", "occupations", "density_matrix"):
            a, b = getattr(result, field), getattr(result, field)
            assert a.dtype == b.dtype == np.float64
            assert not np.shares_memory(a, b)
            if a.size:
                a[0] = np.nan
            np.testing.assert_array_equal(getattr(result, field), b)
            with pytest.raises(AttributeError):
                setattr(result, field, b)
        with pytest.raises(AttributeError):
            result.homo_lumo_gap_ev = 0.0
        assert result.n_alpha is result.n_beta is result.spin_squared is None
        assert result.spin_populations.size == 0
        assert result.alpha_orbital_energies_ev.size == result.beta_orbital_energies_ev.size == 0
        assert result.alpha_occupations.size == result.beta_occupations.size == 0
        assert np.isnan(result.alpha_homo_lumo_gap_ev) and np.isnan(result.beta_homo_lumo_gap_ev)
        frame = hydrogen(0.74)
        frame.meta["units_style"] = "real"
        assert method.calc_forces(frame).shape == (2, 3)
        snapshot = method.last_result()
        assert snapshot.converged
        assert snapshot.density_matrix.shape == density_shape
        assert not np.array_equal(method.calc_energy(hydrogen(0.88)).orbital_energies_ev, levels)
        with pytest.raises(TypeError):
            method.calc_energy(None)
        failed = method.last_result()
        assert not failed.converged
        assert failed.orbital_energies_ev.size == failed.occupations.size == 0
        assert np.isnan(failed.homo_lumo_gap_ev)
        del method
        np.testing.assert_allclose(snapshot.orbital_energies_ev, levels, rtol=0, atol=1e-10)
        np.testing.assert_array_equal(result.orbital_energies_ev, levels)

    @pytest.mark.parametrize("charge, multiplicity", [(0, 1), (1, 2)])
    @pytest.mark.parametrize("entry", ["calc_energy", "calc_forces"])
    @pytest.mark.parametrize("failure", ["units", "overlap", "iterations"])
    def test_failed_trial_withdraws_levels_but_keeps_accepted_guess(self, charge, multiplicity, entry, failure):
        method = atv.semiempirical.AM1(charge=charge, multiplicity=multiplicity)
        xyz = _c2v_water_coords(0.96, 104.5)
        original = _make_water_frame(xyz, _BOX_MOPAC)
        snapshot = method.calc_energy(original)
        fields = [""] if multiplicity == 1 else ["alpha_", "beta_"]
        saved = {}
        for prefix in fields:
            for suffix in ("orbital_energies_ev", "occupations"):
                field = prefix + suffix
                saved[field] = getattr(snapshot, field)
                assert saved[field].dtype == np.float64 and saved[field].shape == (6,)
                copy = getattr(snapshot, field)
                assert not np.shares_memory(copy, saved[field])
                copy[0] = np.nan
        for prefix in {"", *fields}:
            field = prefix + "density_matrix"
            saved[field] = getattr(snapshot, field)
            assert saved[field].dtype == np.float64 and saved[field].shape == (6, 6)
            copy = getattr(snapshot, field)
            assert not np.shares_memory(copy, saved[field])
            copy[0, 0] = np.nan
        heat = snapshot.heat_of_formation_kcal_mol
        assert np.isfinite(heat)
        method.set_max_iter(1)
        moved = xyz.copy()
        moved[1, 0] = 0.0 if failure == "overlap" else 1.06
        trial = _make_water_frame(moved, _BOX_MOPAC)
        if failure == "units":
            trial.meta["units_style"] = "unknown"
        with pytest.raises(RuntimeError if failure == "iterations" else ValueError):
            getattr(method, entry)(trial)
        failed = method.last_result()
        assert failed.n_alpha is failed.n_beta is failed.spin_squared is None
        assert failed.spin_populations.size == 0
        if multiplicity > 1:
            assert snapshot.spin_squared is not None and snapshot.spin_populations.shape == (3,)
        assert not failed.converged and method.has_density()
        assert np.isnan(failed.heat_of_formation_kcal_mol) and np.isnan(method.last_heat_of_formation())
        assert snapshot.converged and snapshot.heat_of_formation_kcal_mol == heat
        if failure == "iterations":
            assert failed.iterations == 1 and failed.total_energy_ev != snapshot.total_energy_ev
        else:
            assert failed.iterations == 0 and np.isnan(failed.total_energy_ev)
            assert np.isnan(failed.energy_ha) and len(failed.mulliken_charges) == 0
        assert np.isnan(method.last_energy()) and method.last_charges().size == 0
        for prefix in ("", "alpha_", "beta_"):
            assert getattr(failed, prefix + "density_matrix").shape == (0, 0)
            assert getattr(failed, prefix + "orbital_energies_ev").size == 0
            assert getattr(failed, prefix + "occupations").size == 0
            assert np.isnan(getattr(failed, prefix + "homo_lumo_gap_ev"))
        # Two iterations suffice at the accepted geometry only with the retained guess.
        method.set_max_iter(2)
        current = method.calc_energy(original)
        assert current.converged and not failed.converged
        for field, values in saved.items():
            np.testing.assert_array_equal(getattr(snapshot, field), values)
            np.testing.assert_allclose(getattr(current, field), values, rtol=0, atol=1e-5)

    def test_spin_diagnostics_are_read_only_snapshots(self):
        frame = _gfn_frame([1], np.zeros((1, 3)))
        method = atv.semiempirical.AM1(multiplicity=2)
        result = method.calc_energy(frame)
        assert isinstance(result.n_alpha, int) and result.n_beta == 0
        assert np.isfinite(result.spin_squared)
        for field in ("n_alpha", "n_beta", "spin_populations", "spin_squared"):
            with pytest.raises(AttributeError):
                setattr(result, field, getattr(result, field))
        spins = result.spin_populations
        assert spins.shape == (1,) and spins.dtype == np.float64
        spins[0] = np.nan
        assert np.isfinite(result.spin_populations[0])
        method.calc_forces(frame)
        snapshot = method.last_result()
        assert snapshot.spin_squared == result.spin_squared
        np.testing.assert_array_equal(snapshot.spin_populations, result.spin_populations)

    @pytest.mark.parametrize("device", _NDDO_DEVICES)
    def test_mounted_hydrogen_has_no_frontier_pair(self, device):
        frame = _gfn_frame([1], np.zeros((1, 3)))
        if device == "cuda":
            frame.box = None
        method = atv.semiempirical.AM1(multiplicity=2, device=device)
        result = method.calc_energy(frame)
        assert result.orbital_energies_ev.size == result.occupations.size == 0
        assert np.isnan(result.homo_lumo_gap_ev)
        np.testing.assert_array_equal(result.alpha_occupations, [1])
        np.testing.assert_array_equal(result.beta_occupations, [0])
        assert result.alpha_orbital_energies_ev.shape == result.beta_orbital_energies_ev.shape == (1,)
        method.calc_forces(frame)
        forced = method.last_result()
        density_shape = (1, 1) if device == "cpu" else (0, 0)
        assert forced.alpha_density_matrix.shape == forced.beta_density_matrix.shape == density_shape
        assert np.isnan(result.alpha_homo_lumo_gap_ev) and np.isnan(result.beta_homo_lumo_gap_ev)
        cap = method.max_iter
        method.set_max_iter(1)
        with pytest.raises(RuntimeError):
            method.calc_energy(frame)
        failed = method.last_result()
        assert not failed.converged
        for prefix in ("alpha_", "beta_"):
            assert getattr(failed, prefix + "orbital_energies_ev").size == 0
            assert getattr(failed, prefix + "occupations").size == 0
            assert np.isnan(getattr(failed, prefix + "homo_lumo_gap_ev"))
            assert getattr(forced, prefix + "orbital_energies_ev").size == 1
        method.set_max_iter(cap)
        if device == "cuda":
            with pytest.raises(ValueError, match="standalone"):
                atv.Evaluate(units="metal", device=device).set_evaluator(method).run(frame)
            return
        driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(2.0, 0.3))
        driver.set_evaluator(method).run(frame)
        mounted = method.last_result()
        assert mounted.converged and mounted.total_energy_ev == frame.meta["energy"]
        np.testing.assert_array_equal(mounted.alpha_occupations, [1])
        np.testing.assert_array_equal(mounted.beta_occupations, [0])
        invalid = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(2.0, 0.3))
        invalid.set_evaluator(atv.semiempirical.AM1(multiplicity=3))
        with pytest.raises(RuntimeError, match="spin electron count"):
            invalid.run(frame)


def _methylene_frame():
    frame = _gfn_frame([6, 1, 1], np.array([[0.0, 0.0, 0.0], [1.08, 0.08, -0.02], [-0.63, 0.94, 0.11]]) + 5.0)
    frame.meta["units_style"] = "metal"
    frame["atoms"]["mass"] = np.array([12.011, 1.008, 1.008])
    for axis in "xyz":
        frame["atoms"]["v" + axis] = np.zeros(3)
    return frame


@needs("ATV_BUILD_MD")
def test_am1_triplet_md_continues_across_calls():
    def trajectory(chunks):
        frame = _methylene_frame()
        method = atv.semiempirical.AM1(multiplicity=3)
        driver = atv.md.MD(units="metal")
        driver.set_neighbor(atv.neighbor.NeighborList(3.0, 0.3))
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.00001))  # 0.01 fs
        driver.set_evaluator(method)
        for steps in chunks:
            driver.run(frame, steps)
            assert method.has_density() and method.last_result().converged
        return frame, method

    split, resumed = trajectory((2, 2))
    full, continuous = trajectory((4,))
    assert split.meta["energy"] == full.meta["energy"]
    for key in ("x", "y", "z", "vx", "vy", "vz", "fx", "fy", "fz", "charge"):
        np.testing.assert_array_equal(split["atoms"][key], full["atoms"][key])
    for method, frame in ((resumed, split), (continuous, full)):
        # Only the spin densities at the final geometry allow this short restart.
        method.set_max_iter(2)
        assert method.calc_energy(frame).converged


@needs("ATV_BUILD_MINIMIZER")
def test_am1_triplet_minimize_commits_lower_energy_step():
    frame = _methylene_frame()
    method = atv.semiempirical.AM1(multiplicity=3)
    initial = method.calc_energy(frame).total_energy_ev
    driver = atv.minimizer.Minimize(units="metal")
    driver.set_neighbor(atv.neighbor.NeighborList(3.0, 0.3))
    driver.set_optimizer(atv.minimizer.SteepestDescent(1e-7, device="cpu"))
    driver.set_evaluator(method)
    driver.add_criterion(atv.minimizer.ForceConverged())
    assert driver.run(frame, 1).iterations == 1
    assert frame.meta["energy"] == method.last_energy() < initial
    del driver
    method.set_max_iter(2)
    assert method.calc_energy(frame).converged


@pytest.mark.parametrize("device", ["cpu", "cuda"] if hasattr(_cpp, "_CudaAM1") else ["cpu"])
def test_am1_doublet_dipole_snapshot(device):
    frame = _gfn_frame([8, 1], np.array([[0.0, 0.0, 0.0], [0.97, 0.02, 0.01]]))
    frame.box = None
    if narrowed(device):
        with pytest.raises(ValueError, match="FP64"):
            atv.semiempirical.AM1(multiplicity=2, device=device)
        return
    method = atv.semiempirical.AM1(multiplicity=2, device=device)
    result = method.calc_energy(frame)
    assert result.dipole_norm_debye > 0
    method.calc_forces(frame)
    saved = method.last_result()
    method.shutdown()
    if device == "cuda":
        assert method.last_result().dipole_debye is None
    np.testing.assert_allclose(saved.dipole_debye, result.dipole_debye, atol=1e-10, rtol=1e-9)


if hasattr(_cpp, "_CudaAM1") and not narrowed("cuda"):

    @pytest.mark.parametrize("name", ["AM1", "RM1", "MNDO", "PM3"])
    @pytest.mark.parametrize("failure, error", [("units", ValueError), ("atoms", RuntimeError), ("none", TypeError)])
    def test_cuda_nested_nddo_rejected_frame_clears_dipole(name, failure, error):
        method = getattr(atv.semiempirical, name)(device="cuda")
        driver = atv.Evaluate(device="cuda", units="metal").set_evaluator(method)
        driver.set_neighbor(atv.neighbor.NeighborList(2.0, 0.3))
        frame = _make_water_frame(_c2v_water_coords(0.96, 104.5), _BOX_MOPAC)
        frame.box = None
        frame.meta["units_style"] = "metal"
        driver.run(frame)
        saved = method.last_result()
        vector = saved.dipole_debye
        assert saved.converged and saved.dipole_norm_debye > 0

        invalid = molpy.Frame() if failure == "atoms" else None
        if failure == "units":
            frame.meta["units_style"] = "invalid"
            invalid = frame
        with pytest.raises(error):
            driver.run(invalid)
        rejected = method.last_result()
        frame.meta["units_style"] = "metal"
        driver.run(frame)
        assert method.last_result().dipole_debye is not None
        np.testing.assert_array_equal(saved.dipole_debye, vector)
        assert rejected.dipole_debye is None and rejected.dipole_norm_debye is None
        assert not rejected.converged
        assert not rejected.orbital_energies_ev.size and not rejected.occupations.size
        assert np.isnan(rejected.homo_lumo_gap_ev)
        assert saved.orbital_energies_ev.size == method.last_result().orbital_energies_ev.size == 6

    @pytest.mark.parametrize("name", [n for n in ("MD", "Minimize") if hasattr(_cpp, "_Cuda" + n)])
    def test_cuda_nddo_loop_rejection_withdraws_result(name):
        method = atv.semiempirical.AM1(device="cuda")
        frame = _make_water_frame(_c2v_water_coords(0.96, 104.5), _BOX_MOPAC)
        frame.box = None
        saved = method.calc_energy(frame)
        if name == "MD":
            driver = atv.md.MD(device="cuda", dt=0.001)
        else:
            driver = atv.minimizer.Minimize(device="cuda").set_optimizer(atv.minimizer.SteepestDescent())
        driver.set_neighbor(atv.neighbor.NeighborList(8.0, 0.0)).set_evaluator(method)
        driver.build()
        assert method.last_result().dipole_debye is not None
        with pytest.raises(TypeError):
            driver.run(None, 1)
        assert method.last_result().dipole_debye is None
        assert method.has_density() and saved.dipole_norm_debye > 0
        rejected = method.last_result()
        assert not rejected.orbital_energies_ev.size and not rejected.occupations.size
        assert np.isnan(rejected.homo_lumo_gap_ev) and saved.orbital_energies_ev.size == 6
