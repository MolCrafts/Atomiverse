"""GFN0-xTB molecular calculations."""

from __future__ import annotations

import json
from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
from _semiempirical import _c2v_water_coords, _gfn_frame, _make_ch4_frame, _make_h2_frame, _make_water_frame


class TestGFN0:
    def test_device_selection(self):
        from atomiverse._binding import _cpp

        method = atv.semiempirical.GFN0()
        assert isinstance(method, atv.semiempirical.GFN0)
        assert method.device == "cpu"
        with pytest.raises(ValueError, match="Unknown device"):
            atv.semiempirical.GFN0(device="other")
        with pytest.raises(ValueError, match="calc_energy"):
            atv.semiempirical.GFN0(with_forces=False)
        if not hasattr(_cpp, "_CudaEvaluate"):
            with pytest.raises(ValueError, match="CUDA binding"):
                atv.semiempirical.GFN0(device="cuda")
            return
        with pytest.raises(ValueError, match="same device"):
            atv.Evaluate(device="cuda").set_evaluator(method)
        for options in ({"multiplicity": 2}, {"electronic_temperature": 300}):
            with pytest.raises(ValueError, match="CUDA GFN0"):
                atv.semiempirical.GFN0(device="cuda", **options)
        gpu = atv.semiempirical.GFN0(device="cuda", charge=2)
        assert (gpu.device, gpu.charge, gpu.multiplicity, gpu.electronic_temperature) == ("cuda", 2, 1, 0)
        with pytest.raises(ValueError, match="same device"):
            atv.Evaluate().set_evaluator(gpu)

    def test_public_outputs(self):
        from atomiverse._binding import _cpp

        for device in ("cpu", "cuda") if hasattr(_cpp, "_CudaEvaluate") else ("cpu",):
            frame = _make_water_frame(_c2v_water_coords(0.96, 104.5), 30.0)
            frame.meta["units_style"] = "metal"
            method = atv.semiempirical.GFN0(device=device, with_forces=True)
            driver = atv.Evaluate(device=device, units="metal").set_evaluator(method)
            driver.set_neighbor(atv.neighbor.NeighborList(22.0, 0.3))
            driver.run(frame)
            energy = method.last_energy()
            assert np.isfinite(energy) and frame.meta["energy"] == pytest.approx(energy)
            charges = method.last_charges()
            assert charges.shape == (3,) and np.any(charges)
            np.testing.assert_allclose(frame["atoms"]["charge"], charges)
            forces = np.column_stack([frame["atoms"]["f" + k] for k in "xyz"])
            assert forces.shape == (3, 3) and np.isfinite(forces).all() and np.any(forces)
            frame["atoms"]["x"] = np.array([0.0, 1.1, -0.24])
            driver.run(frame)
            assert method.last_energy() != pytest.approx(energy)
            assert not np.array_equal(method.last_charges(), charges)
            frame["atoms"]["fx"] = np.full(3, 42.0)
            atv.single_point(frame, method, device=device)
            np.testing.assert_array_equal(frame["atoms"]["fx"], np.full(3, 42.0))
            assert method.calc_forces(frame).shape == (3, 3)

    def test_constructor(self):
        from atomiverse.semiempirical import GFN0

        assert atv.semiempirical.GFN0 is GFN0
        method = GFN0()
        assert method.charge == 0
        with pytest.raises(AttributeError):
            method.charge = 1

        assert method.multiplicity == 1
        with pytest.raises(AttributeError):
            method.multiplicity = 2
        with pytest.raises(ValueError, match="multiplicity"):
            GFN0(multiplicity=0)

    def test_thermal_results(self):
        method = atv.semiempirical.GFN0(electronic_temperature=4000)
        assert method.electronic_temperature == 4000
        with pytest.raises(AttributeError):
            method.electronic_temperature = 0
        with pytest.raises(ValueError, match="temperature"):
            atv.semiempirical.GFN0(electronic_temperature=-1)
        frame = _make_h2_frame(3.0)
        assert method.calc_forces(frame).shape == (2, 3)
        assert method.last_occupations().shape == (4,)
        assert method.last_electron_count() == pytest.approx(2)
        assert method.last_entropy() > 0
        assert method.last_energy() == pytest.approx(frame.meta["energy"])
        assert method.last_internal_energy() > method.last_energy()

    def test_orbital_spectrum(self):
        method = atv.semiempirical.GFN0(electronic_temperature=4000)
        assert method.last_orbital_energies().size == 0
        assert np.isnan(method.last_homo_lumo_gap())
        frame = _make_h2_frame(0.74)
        method.calc_energy(frame)
        levels = method.last_orbital_energies()
        assert levels.shape == method.last_occupations().shape == (4,)
        assert levels.dtype == np.float64
        gap = method.last_homo_lumo_gap()
        assert gap == levels[1] - levels[0] > 0

        # Orbital energies stay in eV when the Frame uses Hartree.
        method.calc_forces(atv.units.convert(frame, "electron"))
        np.testing.assert_allclose(method.last_orbital_energies(), levels, atol=1e-10, rtol=0)
        assert method.last_homo_lumo_gap() == pytest.approx(gap, abs=1e-10, rel=0)
        levels.fill(np.nan)
        assert np.isfinite(method.last_orbital_energies()).all()
        with pytest.raises(TypeError, match=r"molpy\.Frame"):
            method.calc_forces(None)
        assert method.last_orbital_energies().size == method.last_occupations().size == 0
        assert np.isnan(method.last_homo_lumo_gap())

        method.calc_energy(frame)
        with pytest.raises(RuntimeError, match="unsupported element"):
            method.calc_energy(_gfn_frame([10], np.zeros((1, 3))))
        assert method.last_orbital_energies().size == 0
        assert np.isnan(method.last_homo_lumo_gap())

    # xTB 6.8.0, neutral CH2 (Å): --gfn 0 --chrg 0 --uhf 2 --etemp 0 --acc 1.0 --grad --json --norestart
    # SCF energy (Eh) and negative gradients (Eh/bohr), converted to eV and eV/Å; partial charges (e).
    def test_triplet(self):
        xyz = np.array([[0.01, -0.02, 0.03], [1.09, 0.04, -0.05], [-0.53, 0.91, 0.13]])
        energy = -83.12863146449453
        frame = molpy.Frame()
        frame.meta["units_style"] = "electronic"
        atoms = molpy.Block()
        atoms.insert("atomic_number", np.array([6, 1, 1], dtype=np.uint32))
        for key, column in zip("xyz", xyz.T, strict=True):
            atoms.insert(key, column.copy())
        frame["atoms"] = atoms
        forces = atv.semiempirical.GFN0(charge=0, multiplicity=3).calc_forces(frame)
        expected = [
            [0.6822017659384456, 0.998163806575555, 0.009483017635655006],
            [-0.23655201786240646, -0.5973184211933682, -0.018988668457941286],
            [-0.4456497480760341, -0.4008453853822022, 0.00950565082228628],
        ]
        np.testing.assert_allclose(forces, expected, atol=1e-3, rtol=0)
        assert frame.meta["energy"] == pytest.approx(energy, abs=1e-4, rel=0)
        np.testing.assert_allclose(frame["atoms"]["charge"], [-0.45470483, 0.22689568, 0.22780915], atol=1e-6, rtol=0)

    def test_boron_silicon_frame(self):
        xyz = np.array([[0.0, 0.0, 0.0], [1.92, 0.07, -0.04]])
        frame = _gfn_frame([5, 14], xyz)
        method = atv.semiempirical.GFN0(multiplicity=2)
        forces = method.calc_forces(frame)
        assert forces.shape == (2, 3)
        assert np.isfinite(forces).all()
        assert method.last_energy() == pytest.approx(frame.meta["energy"])
        np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())
        assert method.last_occupations().shape == (13,)
        with pytest.raises(RuntimeError, match="unsupported element Z=10"):
            method.calc_energy(_gfn_frame([5, 10], xyz))

    def test_single_point_ammonium(self):
        frame = _make_ch4_frame()
        frame.meta["units_style"] = "metal"
        frame["atoms"]["atomic_number"] = np.array([7, 1, 1, 1, 1], dtype=np.uint32)
        frame["atoms"]["mass"] = np.array([14.007] + [1.008] * 4)
        frame["atoms"]["charge"] = np.full(5, 42.0)
        method = atv.semiempirical.GFN0(charge=1)
        atv.single_point(frame, method)
        assert method.charge == 1
        assert np.isfinite(method.last_energy())
        assert frame.meta["energy"] == pytest.approx(method.last_energy())
        assert np.sum(frame["atoms"]["charge"]) == pytest.approx(1.0)

    def test_evaluate_reuses_method(self):
        frame = _make_water_frame(_c2v_water_coords(0.96, 104.5), 20.0)
        frame.meta["units_style"] = "metal"
        method = atv.semiempirical.GFN0(charge=1, multiplicity=2)
        driver = atv.Evaluate(units="metal").set_evaluator(method)
        driver.set_neighbor(atv.neighbor.NeighborList(22.0, 0.3))
        driver.run(frame)
        energy = method.last_energy()
        force = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
        assert np.isfinite(force).all() and np.any(force)
        assert np.sum(frame["atoms"]["charge"]) == pytest.approx(1, abs=1e-6)
        del method
        frame["atoms"]["x"] = np.array([0.0, 1.1, -0.24])
        driver.run(frame)
        assert frame.meta["energy"] != pytest.approx(energy)

    def test_molecular_coverage(self):
        frame = _gfn_frame([1, 1], np.array([[0.0, 0.0, 0.0], [25.0, 0.0, 0.0]]))
        frame.meta["units_style"] = "metal"
        method = atv.semiempirical.GFN0()
        forces = method.calc_forces(frame)
        assert forces.shape == (2, 3)
        assert np.isfinite(forces).all()
        assert method.last_charges().shape == (2,)
        with pytest.raises(RuntimeError, match="no neighbor list was registered"):
            atv.Evaluate(units="metal").set_evaluator(method).run(frame)
        short = atv.Evaluate(units="metal").set_evaluator(method)
        short.set_neighbor(atv.neighbor.NeighborList(22.0, 0.3))
        with pytest.raises(ValueError, match=r"NeighborList.*entire molecule"):
            short.run(frame)
        assert method.last_charges().size == 0
        driver = atv.Evaluate(units="metal").set_evaluator(method)
        driver.set_neighbor(atv.neighbor.NeighborList(26.0, 0.3))
        driver.run(frame)
        assert method.last_energy() == frame.meta["energy"]
        assert frame.meta["units_style"] == "metal"
        np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())
        np.testing.assert_allclose(np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]), forces)

    @pytest.mark.parametrize(
        "numbers, distance, temperature", [([17, 9], 1.65, 0), ([53, 35], 2.53, 300)], ids=["ClF", "IBr"]
    )
    def test_calc_energy_and_forces_interhalogen(self, numbers, distance, temperature):
        frame = _gfn_frame(numbers, np.array([[0.0, 0.0, 0.0], [distance, 0.12, -0.08]]))
        method = atv.semiempirical.GFN0(electronic_temperature=temperature)
        method.calc_energy(frame)
        energy = frame.meta["energy"]
        np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())
        forces = method.calc_forces(frame)
        assert forces.shape == (2, 3)
        assert np.isfinite(forces).all() and np.any(forces)
        assert method.last_energy() == pytest.approx(energy)
        np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]))

    @pytest.mark.parametrize("z,reason", [(10, "unsupported element Z=10"), (7, "odd")])
    def test_single_point_rejects_invalid_molecule(self, z, reason):
        frame = _make_water_frame(_c2v_water_coords(0.96, 104.5), 20.0)
        frame.meta["units_style"] = "metal"
        frame["atoms"]["atomic_number"] = np.array([z, 1, 1], dtype=np.uint32)
        with pytest.raises((ValueError, RuntimeError), match=reason):
            atv.single_point(frame, atv.semiempirical.GFN0())


# xtb 6.8.0, XYZ in Å, --gfn 0 --grad --chrg Q --uhf (M-1) --etemp 0 --acc 1 --json --norestart.
# gradient SCF energy and negative derivatives converted with 27.211386245988 eV/Eh
# and 1.8897261245650618 Bohr/Å. Charges are xtbout.json partial charges.
_GFN0_PS = [json.loads(line) for line in (Path(__file__).parents[1] / "data/gfn0_ps.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("pin", [p for p in _GFN0_PS if p["case"] in ("ps", "ps_plus")], ids=lambda p: p["case"])
def test_gfn0_phosphorus_sulfur(pin):
    frame = _gfn_frame(pin["Z"], np.array(pin["xyz_A"]))
    frame["atoms"]["charge"] = np.full(len(pin["Z"]), 42.0)
    method = atv.semiempirical.GFN0(charge=pin["charge"], multiplicity=pin["multiplicity"])
    result = method.calc_energy(frame)
    assert result.energy_ha * 27.211386245988 == pytest.approx(pin["energy_eV"], abs=1e-4, rel=0)
    np.testing.assert_allclose(frame["atoms"]["charge"], pin["charges"], atol=1e-6, rtol=0)
    forces = method.calc_forces(frame)
    np.testing.assert_allclose(forces, pin["forces_eV_A"], atol=1e-3, rtol=0)
    np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]))
    assert frame.meta["energy"] == pytest.approx(pin["energy_eV"], abs=1e-4, rel=0)
