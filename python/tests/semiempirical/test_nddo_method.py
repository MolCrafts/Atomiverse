"""Construction, controls and evaluator ownership for NDDO methods."""

from __future__ import annotations

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless
from _precision import narrowed

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
from _semiempirical import _BOX_MOPAC, _c2v_water_coords, _make_acetate_frame, _make_ch4_frame, _make_water_frame
from atomiverse._binding import _cpp

# ── AM1 construction (parameters assigned in the constructor) ───────


class TestAM1:
    def test_default_construction(self) -> None:
        """AM1() carries the documented defaults."""
        m = atv.semiempirical.AM1()
        assert m.charge == 0
        assert m.multiplicity == 1
        assert m.max_iter == 200
        assert m.density_tol == pytest.approx(1e-8)
        assert m.energy_tol == pytest.approx(1e-10)

    def test_doublet_requires_odd_electron_count(self) -> None:
        frame = _make_water_frame(_c2v_water_coords(0.96, 104.5), 20.0)
        with pytest.raises(RuntimeError, match="multiplicity"):
            atv.semiempirical.AM1(multiplicity=2).calc_energy(frame)
        ion = atv.semiempirical.AM1(charge=1, multiplicity=2)
        ion.calc_energy(frame)
        assert ion.has_density()
        assert ion.last_charges().sum() == pytest.approx(1.0)

    def test_standalone_cuda_ion(self) -> None:
        if not hasattr(_cpp, "_CudaAM1"):
            with pytest.raises(ValueError, match="CUDA"):
                atv.semiempirical.AM1(charge=1, multiplicity=2, device="cuda")
            return
        frame = molpy.Frame(
            {
                "atoms": {
                    "atomic_number": np.array([1, 1]),
                    "x": np.array([0.0, 0.9]),
                    "y": np.zeros(2),
                    "z": np.zeros(2),
                }
            }
        )
        frame.meta["units_style"] = "electronic"
        ion = atv.semiempirical.AM1(charge=1, multiplicity=2, device="cuda")
        assert (ion.charge, ion.multiplicity, ion.device) == (1, 2, "cuda")
        forces = ion.calc_forces(frame)
        assert forces.shape == (2, 3)
        np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"][k] for k in ("fx", "fy", "fz")]))
        assert ion.last_energy() == frame.meta["energy"]
        np.testing.assert_array_equal(ion.last_charges(), frame["atoms"]["charge"])
        with pytest.raises(ValueError, match="parity"):
            atv.semiempirical.AM1(charge=1, device="cuda").calc_energy(frame)
        with pytest.raises(ValueError, match="standalone"):
            atv.Evaluate(device="cuda", units="metal").set_evaluator(
                atv.semiempirical.AM1(charge=-2, device="cuda")
            ).run(frame)

    def test_fresh_cuda_ion_discards_previous_density(self):
        if not hasattr(_cpp, "_CudaAM1"):
            with pytest.raises(ValueError, match="CUDA"):
                atv.semiempirical.AM1(charge=-1, device="cuda")
            return
        frame = molpy.Frame(
            {
                "atoms": {
                    "atomic_number": np.array([8, 1]),
                    "x": np.array([0.0, 0.96]),
                    "y": np.zeros(2),
                    "z": np.zeros(2),
                }
            }
        )
        frame.meta["units_style"] = "electronic"
        first = atv.semiempirical.AM1(charge=-1, device="cuda")
        first.calc_energy(frame)
        assert first.has_density()
        del first
        second = atv.semiempirical.AM1(charge=-1, device="cuda")
        assert not second.has_density()
        assert np.isnan(second.last_energy())
        assert len(second.last_charges()) == 0
        second.set_max_iter(2)
        with pytest.raises(RuntimeError, match="budget"):
            second.calc_energy(frame)
        assert not second.has_density()
        second.set_max_iter(200)
        assert second.calc_forces(frame).shape == (2, 3)

    def test_kwargs_roundtrip(self) -> None:
        """Constructor kwargs land on the matching getters."""
        m = atv.semiempirical.AM1(charge=-1, multiplicity=2, sto6g=True)
        assert (m.charge, m.multiplicity, m.sto6g) == (-1, 2, True)

    def test_set_convergence_derives_energy_tolerance(self) -> None:
        m = atv.semiempirical.AM1()
        m.set_convergence(density_tol=1e-6)
        assert m.energy_tol == pytest.approx(1e-8)
        m.set_convergence(density_tol=1e-6, energy_tol=1e-9)
        assert m.energy_tol == pytest.approx(1e-9)
        with pytest.raises(ValueError, match="AM1: density_tol"):
            m.set_convergence(0)

    @pytest.mark.parametrize(
        "factory", [atv.semiempirical.AM1, atv.semiempirical.RM1, atv.semiempirical.MNDO, atv.semiempirical.PM3]
    )
    def test_identity_and_live_controls(self, factory) -> None:
        """Identity is fixed; numerical controls belong to the mounted method."""
        m = factory()
        assert isinstance(m, getattr(_cpp, factory.__name__))
        assert m.device == "cpu"
        for name in ("charge", "multiplicity", "max_iter", "density_tol", "energy_tol"):
            with pytest.raises(AttributeError):
                setattr(m, name, 2)
        m.set_max_iter(300)
        m.set_convergence(1e-9, 1e-11)
        assert (m.max_iter, m.density_tol, m.energy_tol) == (300, 1e-9, 1e-11)
        assert callable(m.calc_energy) and callable(m.calc_forces)
        assert not m.has_density()
        assert (
            atv.semiempirical.AM1Result
            is atv.semiempirical.RM1Result
            is atv.semiempirical.MNDOResult
            is atv.semiempirical.PM3Result
        )

    @pytest.mark.parametrize(
        "factory", [atv.semiempirical.AM1, atv.semiempirical.RM1, atv.semiempirical.MNDO, atv.semiempirical.PM3]
    )
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if hasattr(_cpp, "_CudaAM1") else ["cpu"])
    def test_dipole_snapshots_and_failed_solve(self, factory, device):
        method = factory(device=device)
        assert method.last_result().dipole_debye is None
        assert method.last_result().dipole_norm_debye is None
        method.set_convergence(1e-11, 1e-12)
        frame = _make_water_frame(_c2v_water_coords(0.96, 104.5), _BOX_MOPAC)
        if device == "cuda":
            frame.box = None
        if narrowed(device):
            with pytest.raises(ValueError, match="FP64"):
                method.calc_energy(frame)
            assert method.last_result().dipole_debye is None
            return
        energy = method.calc_energy(frame)
        np.testing.assert_array_equal(method.last_result().dipole_debye, energy.dipole_debye)
        vector = energy.dipole_debye
        assert vector.shape == (3,) and vector.dtype == np.float64
        assert 1 < energy.dipole_norm_debye < 3  # water, in Debye
        assert energy.dipole_norm_debye == pytest.approx(np.linalg.norm(vector))
        for name in ("dipole_debye", "dipole_norm_debye"):
            with pytest.raises(AttributeError):
                setattr(energy, name, None)
        vector[:] = 0
        assert np.linalg.norm(energy.dipole_debye) > 1

        frame.meta["units_style"] = "invalid"
        with pytest.raises(ValueError, match="unknown style"):
            method.calc_forces(frame)
        rejected = method.last_result()
        assert not rejected.converged
        assert rejected.dipole_debye is None and rejected.dipole_norm_debye is None
        assert rejected.orbital_energies_ev.size == 0 and np.isnan(rejected.homo_lumo_gap_ev)
        assert energy.converged
        assert energy.orbital_energies_ev.size > 0
        assert np.linalg.norm(energy.dipole_debye) > 1

        frame.meta["units_style"] = "real"
        assert method.calc_forces(frame).shape == (3, 3)
        forces = method.last_result()
        np.testing.assert_allclose(forces.dipole_debye, energy.dipole_debye, atol=1e-8, rtol=0)
        method.set_max_iter(1)
        failure = "did not converge" if device == "cpu" else "exhausted"
        with pytest.raises(RuntimeError, match=failure):
            method.calc_energy(frame)
        failed = method.last_result()
        assert not failed.converged and failed.dipole_debye is None and failed.dipole_norm_debye is None
        assert method.has_density()
        method.set_max_iter(300)
        assert method.calc_energy(frame).dipole_debye is not None
        assert forces.converged and forces.dipole_debye is not None
        assert failed.dipole_debye is None

        for entry in (method.calc_energy, method.calc_forces):
            saved = method.calc_energy(frame)
            with pytest.raises(TypeError, match=r"expected a molpy\.Frame"):
                entry(None)
            rejected = method.last_result()
            assert not rejected.converged
            assert rejected.dipole_debye is None and rejected.dipole_norm_debye is None
            assert rejected.orbital_energies_ev.size == 0 and rejected.occupations.size == 0
            assert np.isnan(rejected.homo_lumo_gap_ev) and np.isnan(rejected.heat_of_formation_kcal_mol)
            assert saved.converged and saved.dipole_debye is not None
            assert saved.orbital_energies_ev.size > 0

        nested = factory(device=device)
        nested.set_convergence(1e-11, 1e-12)
        driver = atv.Evaluate(device=device, units="real")
        driver.set_neighbor(atv.neighbor.NeighborList(2.0, 0.3))
        driver.set_evaluator(nested).run(frame)
        np.testing.assert_allclose(nested.last_result().dipole_debye, energy.dipole_debye, atol=1e-8, rtol=0)

    @pytest.mark.parametrize(
        "factory", [atv.semiempirical.AM1, atv.semiempirical.RM1, atv.semiempirical.MNDO, atv.semiempirical.PM3]
    )
    def test_borrowed_evaluate_keeps_method_alive(self, factory) -> None:
        """Mounting adds an owning Python reference without cloning controls."""
        import sys

        method = factory()
        before = sys.getrefcount(method)
        evaluation = atv.Evaluate().set_evaluator(method)
        assert sys.getrefcount(method) > before
        method.set_max_iter(7)
        assert method.max_iter == 7
        del evaluation
        assert sys.getrefcount(method) == before

    @pytest.mark.parametrize(
        "factory", [atv.semiempirical.AM1, atv.semiempirical.RM1, atv.semiempirical.MNDO, atv.semiempirical.PM3]
    )
    @pytest.mark.parametrize("driver_name", ["MD", "Minimize"])
    def test_loop_mount_keeps_native_method(self, factory, driver_name) -> None:
        import sys

        if not hasattr(_cpp, driver_name):
            pytest.skip(f"{driver_name} binding not built")
        method = factory()
        count = sys.getrefcount(method)
        driver = {"MD": lambda: atv.md.MD, "Minimize": lambda: atv.minimizer.Minimize}[driver_name]()().set_evaluator(
            method
        )
        assert sys.getrefcount(method) > count
        method.set_max_iter(11)
        assert not method.has_density()
        del driver
        assert sys.getrefcount(method) == count

    @pytest.mark.parametrize(
        "factory", [atv.semiempirical.AM1, atv.semiempirical.RM1, atv.semiempirical.MNDO, atv.semiempirical.PM3]
    )
    def test_backend_selection_is_explicit(self, factory) -> None:
        with pytest.raises(ValueError, match="Unknown device"):
            factory(device="metal")
        if not hasattr(_cpp, "_Cuda" + factory.__name__):
            with pytest.raises(ValueError, match="CUDA"):
                factory(device="cuda")
        else:
            method = factory(device="cuda")
            assert isinstance(method, getattr(_cpp, "_Cuda" + factory.__name__))
            assert method.device == "cuda"
            with pytest.raises(ValueError, match="same device"):
                atv.Evaluate().set_evaluator(method)

    @pytest.mark.parametrize("factory", [atv.semiempirical.MNDO, atv.semiempirical.PM3])
    @pytest.mark.parametrize(
        "identity, message", [({"charge": 1}, "even electron count"), ({"multiplicity": 3}, "singlet")]
    )
    def test_cpu_new_method_identity_rejected_before_scf(self, factory, identity, message) -> None:
        """CPU stores identity in the ctor, then rejects unsupported preparation."""
        method = factory(**identity)
        for key, value in identity.items():
            assert getattr(method, key) == value
        frame = _make_water_frame(_c2v_water_coords(0.96, 104.5), 20.0)
        frame.meta["energy"] = 123.0
        with pytest.raises(ValueError, match=message):
            method.calc_energy(frame)
        assert not method.has_density()
        assert np.isnan(method.last_energy())
        assert frame.meta["energy"] == 123.0

    @pytest.mark.parametrize("factory", [atv.semiempirical.MNDO, atv.semiempirical.PM3])
    @pytest.mark.parametrize("charge", [1, -1])
    def test_ion_standalone_and_mounted(self, factory, charge) -> None:
        if charge == 1:
            frame = _make_ch4_frame()
            frame["atoms"]["atomic_number"][0] = 7  # ammonium
            frame["atoms"]["mass"][0] = 14.007
        else:
            frame = _make_acetate_frame(with_bonds=False)
        frame.meta["units_style"] = "metal"
        n = len(frame["atoms"]["x"])
        method = factory(charge=charge)
        method.set_convergence(1e-10)
        for key in ("fx", "fy", "fz"):
            frame["atoms"][key] = np.full(n, 7.0)
        energy = method.calc_energy(frame)
        assert energy.converged and energy.total_energy_ev == frame.meta["energy"]
        np.testing.assert_array_equal(energy.mulliken_charges, frame["atoms"]["charge"])
        for key in ("fx", "fy", "fz"):
            np.testing.assert_array_equal(frame["atoms"][key], np.full(n, 7.0))
        forces = method.calc_forces(frame)
        assert forces.shape == (n, 3) and np.isfinite(forces).all()
        heat = method.last_heat_of_formation()
        assert np.isfinite(heat)

        def check_publication(current):
            result = current.last_result()
            assert result.converged and current.charge == charge
            assert result.total_energy_ev == pytest.approx(energy.total_energy_ev, abs=1e-8)
            assert current.last_energy() == pytest.approx(result.total_energy_ev, abs=1e-8)
            assert frame.meta["energy"] == pytest.approx(result.total_energy_ev, abs=1e-8)
            assert current.last_heat_of_formation() == pytest.approx(heat, abs=1e-8)
            assert sum(result.mulliken_charges) == pytest.approx(charge, abs=1e-8)
            np.testing.assert_allclose(result.mulliken_charges, frame["atoms"]["charge"], rtol=0, atol=1e-8)
            np.testing.assert_allclose(result.forces_ev_a, forces.ravel(), rtol=0, atol=1e-7)
            columns = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
            np.testing.assert_allclose(columns, forces, rtol=0, atol=1e-7)

        check_publication(method)
        mounted = factory(charge=charge)
        mounted.set_convergence(1e-10)
        driver = atv.Evaluate(units="metal").set_evaluator(mounted)
        driver.set_neighbor(atv.neighbor.NeighborList(5.0, 0.3))
        for _ in range(2):
            frame.meta["energy"] = 123.0
            for key in ("charge", "fx", "fy", "fz"):
                frame["atoms"][key][:] = 7.0
            driver.run(frame)
            check_publication(mounted)

    @pytest.mark.parametrize("factory", [atv.semiempirical.MNDO, atv.semiempirical.PM3])
    @pytest.mark.parametrize("identity", [{"charge": 1}, {"multiplicity": 3}])
    def test_cuda_new_method_identity_rejected_at_construction(self, factory, identity) -> None:
        if not hasattr(_cpp, "_Cuda" + factory.__name__):
            pytest.skip("CUDA binding not built")
        with pytest.raises(ValueError, match=r"zero charge|closed-shell molecules only"):
            factory(device="cuda", **identity)
