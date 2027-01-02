"""IPEA-xTB controls, Hessians and vertical energies."""

from __future__ import annotations

import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
from _semiempirical import _gfn_frame, _make_h2_frame, _make_water_frame
from _semiempirical import ch4_frame as ch4_frame


@needs("ATV_BUILD_POTENTIALS")
@pytest.mark.parametrize("name", ["GFN1", "IPEA"])
@pytest.mark.parametrize("cutoff", [None, 1.1])
def test_xtb_molecular_neighbors(name, cutoff):
    frame = _make_water_frame(np.array([[0.0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]), 20)
    frame.meta["units_style"] = "metal"
    method = getattr(atv.semiempirical, name)()
    driver = atv.Evaluate(units="metal").set_evaluator(method)
    if cutoff is not None:
        # The skin covers the H-H pair, the physical cutoff does not.
        driver.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.6))
    with pytest.raises(RuntimeError, match=r"neighbor list|NeighborList"):
        driver.run(frame)
    assert not len(method.last_charges())


class TestIPEA:
    def test_parent_orbitals_are_independent_copies_in_ev(self):
        method = atv.semiempirical.IPEA()
        frame = _make_h2_frame(0.74)
        method.calc_energy(frame)
        levels = method.last_orbital_energies()
        occupations = method.last_occupations()
        assert levels.shape == occupations.shape == (4,)
        assert levels.dtype == occupations.dtype == np.float64
        assert method.last_homo_lumo_gap() == levels[1] - levels[0] > 0
        for getter in (method.last_orbital_energies, method.last_occupations):
            getter().fill(np.nan)
            assert np.isfinite(getter()).all()

        # The new Frame reports Hartree, while the spectrum stays in eV.
        method.calc_forces(atv.units.convert(frame, "electron"))
        np.testing.assert_allclose(method.last_orbital_energies(), levels, rtol=0, atol=1e-10)
        np.testing.assert_array_equal(method.last_occupations(), occupations)
        with pytest.raises(TypeError, match=r"molpy\.Frame"):
            method.calc_energy(None)
        assert method.last_orbital_energies().size == method.last_occupations().size == 0
        assert np.isnan(method.last_homo_lumo_gap())
        assert np.isfinite(levels).all() and np.isfinite(occupations).all()

    def test_parent_observables_are_independent_arrays(self):
        method = atv.semiempirical.IPEA()
        assert method.last_bond_orders().shape == (0, 0)
        with pytest.raises(RuntimeError, match="calc_energy"):
            method.last_dipole()
        method.set_compute_vip(True)
        method.set_compute_vea(True)
        method.calc_energy(_make_h2_frame(0.74))
        for read, shape in ((method.last_bond_orders, (2, 2)), (method.last_dipole, (3,))):
            values = read()
            assert values.shape == shape and values.dtype == np.float64
            values.fill(np.nan)
            assert np.isfinite(read()).all()
        with pytest.raises(TypeError):
            method.calc_forces(None)
        assert method.last_bond_orders().shape == (0, 0)
        with pytest.raises(RuntimeError, match="calc_energy"):
            method.last_dipole()

    def test_calc_forces_phosphorus_sulfur(self):
        frame = _gfn_frame([15, 16, 1], np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 1.94], [1.31, 0.03, -0.53]]))
        method = atv.semiempirical.IPEA()
        forces = method.calc_forces(frame)
        assert forces.shape == (3, 3)
        assert np.isfinite(forces).all()
        assert frame.meta["energy"] == method.last_energy()
        np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())

    @needs("ATV_BUILD_VIB")
    def test_hessian_owns_force_settings(self, ch4_frame):
        method = atv.semiempirical.IPEA()
        atv.single_point(ch4_frame, method)
        previous = method.last_energy(), method.last_scc_iterations()
        method.set_compute_vip(True)
        method.set_compute_vea(True)
        driver = atv.vibration.Hessian()
        driver.set_neighbor(atv.neighbor.NeighborList(3.0, 0.3))
        driver.set_evaluator(method)
        method.set_max_iter(1)
        xyz = [np.array(ch4_frame["atoms"][key]) for key in "xyz"]
        result = driver.run(ch4_frame)
        matrix, modes = result.hessian, result.frequencies
        assert matrix.shape == (15, 15)
        assert np.isfinite(matrix).all()
        np.testing.assert_allclose(matrix, matrix.T, atol=1e-8, rtol=0)
        assert not result.is_linear and result.n_imaginary == 0
        assert modes.shape == (9,)
        assert np.isfinite(modes).all() and (modes > 0).all()
        np.testing.assert_allclose(driver.run(ch4_frame).hessian, matrix)
        for key, values in zip("xyz", xyz, strict=True):
            np.testing.assert_allclose(ch4_frame["atoms"][key], values, atol=1e-12, rtol=0)
        # A new geometry must get its own equilibrium populations.
        ch4_frame["atoms"]["x"] = xyz[0] * 1.05
        fresh = atv.vibration.Hessian()
        fresh.set_neighbor(atv.neighbor.NeighborList(3.0, 0.3))
        fresh.set_evaluator(atv.semiempirical.IPEA())
        np.testing.assert_allclose(
            driver.run(ch4_frame).hessian,
            fresh.run(ch4_frame).hessian,
            atol=1e-10,
            rtol=0,
        )
        assert method.compute_vip and method.compute_vea
        assert previous == (method.last_energy(), method.last_scc_iterations())
        with pytest.raises(RuntimeError, match="already run"):
            driver.set_evaluator(method)

    @needs("ATV_BUILD_VIB")
    def test_hessian_rejects_wrong_parity(self, ch4_frame):
        driver = atv.vibration.Hessian()
        driver.set_neighbor(atv.neighbor.NeighborList(3.0, 0.3))
        driver.set_evaluator(atv.semiempirical.IPEA(charge=1))
        with pytest.raises(RuntimeError, match="parity"):
            driver.run(ch4_frame)

    @needs("ATV_BUILD_VIB")
    def test_hessian_preserves_doublet(self):
        frame = _gfn_frame([7, 1, 1], np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]))
        driver = atv.vibration.Hessian()
        driver.set_neighbor(atv.neighbor.NeighborList(3.0, 0.3))
        driver.set_evaluator(atv.semiempirical.IPEA(multiplicity=2))
        matrix = driver.run(frame).hessian
        assert matrix.shape == (9, 9)
        assert np.isfinite(matrix).all()
        np.testing.assert_allclose(matrix, matrix.T, atol=1e-8, rtol=0)

    @needs("ATV_BUILD_VIB")
    def test_hessian_respects_scc_limit(self, ch4_frame):
        driver = atv.vibration.Hessian()
        driver.set_neighbor(atv.neighbor.NeighborList(3.0, 0.3))
        method = atv.semiempirical.IPEA()
        method.set_max_iter(1)
        driver.set_evaluator(method)
        with pytest.raises(RuntimeError, match="SCC did not converge in 1"):
            driver.run(ch4_frame)

    def test_constructor_and_controls(self):
        from atomiverse.semiempirical import IPEA

        assert IPEA is atv.semiempirical.IPEA
        method = IPEA(charge=2, multiplicity=1)
        assert (method.charge, method.multiplicity) == (2, 1)
        assert not (method.compute_vip or method.compute_vea)
        method.set_convergence(1e-9)
        method.set_max_iter(150)
        method.set_mixing(0.3)
        assert (method.tol, method.max_iter, method.mix_beta) == (1e-9, 150, 0.3)

    def test_vertical_energies_only_on_request(self, ch4_frame):
        method = atv.semiempirical.IPEA()
        method.calc_energy(ch4_frame)
        assert np.isnan([method.last_vip(), method.last_vea()]).all()
        method.set_compute_vip(True)
        method.set_compute_vea(True)
        method.calc_energy(ch4_frame)
        assert method.last_vip() > 0 > method.last_vea()

    def test_open_shell_daughter_settings_and_frame_results(self, ch4_frame):
        method = atv.semiempirical.IPEA(charge=1, multiplicity=2)
        method.set_compute_vip(True)
        method.set_compute_vea(True, daughter_multiplicity=3)
        forces = method.calc_forces(ch4_frame)
        assert (method.vip_multiplicity, method.vea_multiplicity) == (1, 3)
        assert np.isfinite([method.last_vip(), method.last_vea()]).all()
        # Same electronic-unit methane cation as IPEA.CalcEnergyMatchesMethaneRedox.
        assert method.last_energy() == pytest.approx(-109.23506057136008, abs=1e-4, rel=0)
        assert ch4_frame.meta["energy"] == method.last_energy()
        assert forces.shape == (5, 3)
        atoms = ch4_frame["atoms"]
        np.testing.assert_array_equal(np.column_stack([atoms["f" + k] for k in "xyz"]), forces)
        np.testing.assert_array_equal(atoms["charge"], method.last_charges())
        method.set_compute_vip(True, daughter_multiplicity=3)
        assert np.isnan(method.last_vip()) and np.isfinite(method.last_vea())
        method.set_compute_vea(True)
        assert np.isnan(method.last_vea())
        assert (method.vip_multiplicity, method.vea_multiplicity) == (3, 1)

    def test_invalid_parent_and_daughter_counts(self, ch4_frame):
        with pytest.raises(ValueError, match="multiplicity must be positive"):
            atv.semiempirical.IPEA(multiplicity=0)
        with pytest.raises(RuntimeError, match="parity"):
            atv.single_point(ch4_frame, atv.semiempirical.IPEA(charge=1))
        method = atv.semiempirical.IPEA(multiplicity=2)
        for switch in (method.set_compute_vip, method.set_compute_vea):
            with pytest.raises(ValueError, match="disabled"):
                switch(False, daughter_multiplicity=1)
            with pytest.raises(ValueError, match="differ by one"):
                switch(True, daughter_multiplicity=2)
        h = _gfn_frame([1], np.zeros((1, 3)))
        method.set_compute_vip(True)
        method.calc_energy(h)
        assert np.isfinite(method.last_vip()) and np.isnan(method.last_vea())
        method.set_compute_vip(True, 3)
        with pytest.raises(RuntimeError, match="too few electrons"):
            method.calc_energy(h)
        assert np.isnan(method.last_vip())

    @pytest.mark.parametrize(
        "numbers,distance",
        [([1, 5], 1.23), ([1, 9], 0.93), ([14, 8], 1.51), ([1, 17], 1.28), ([1, 35], 1.42), ([1, 53], 1.61)],
    )
    def test_diatomic_vertical_gaps(self, numbers, distance):
        frame = _gfn_frame(numbers, np.array([[0.0, 0.0, 0.0], [distance, 0.0, 0.0]]))
        method = atv.semiempirical.IPEA()
        method.set_compute_vip(True)
        method.set_compute_vea(True, daughter_multiplicity=2)
        forces = method.calc_forces(frame)
        assert (method.vip_multiplicity, method.vea_multiplicity) == (2, 2)
        assert np.isfinite([method.last_vip(), method.last_vea()]).all()
        assert forces.shape == (2, 3)
        assert np.isfinite(forces).all()
        assert frame.meta["energy"] == method.last_energy()
        np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())

    def test_single_point_rejects_unsupported_species(self):
        frame = _gfn_frame([10], np.zeros((1, 3)))
        with pytest.raises(RuntimeError, match=r"unsupported element Z=10.*Use H/B/C/N/O/F/Si/P/S/Cl/Br/I"):
            atv.single_point(frame, atv.semiempirical.IPEA())


def test_ipea_cuda_driver():
    from atomiverse._binding import _cpp

    if not hasattr(_cpp, "_CudaEvaluate"):
        with pytest.raises(ValueError, match="CUDA"):
            atv.semiempirical.IPEA(device="cuda")
        return
    with pytest.raises(ValueError, match="multiplicity"):
        atv.semiempirical.IPEA(device="cuda", multiplicity=2)
    method = atv.semiempirical.IPEA(device="cuda", with_forces=True)
    frame = _make_water_frame(np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]), 30.0)
    frame.meta["units_style"] = "metal"
    driver = atv.Evaluate(device="cuda", units="metal")
    driver.set_neighbor(atv.neighbor.NeighborList(2.0, 0.3))
    driver.set_evaluator(method)
    driver.run(frame)
    assert frame.meta["energy"] == pytest.approx(method.last_energy())
    assert np.isfinite(method.last_energy())
    assert method.last_charges().shape == (3,)
    np.testing.assert_allclose(frame["atoms"]["charge"], method.last_charges())
    assert method.last_scc_iterations() > 0
    assert method.last_scc_residual() < method.tol
    assert np.any(frame["atoms"]["fx"])
    method.set_max_iter(1)
    with pytest.raises(RuntimeError, match="SCC"):
        method.calc_energy(frame)
