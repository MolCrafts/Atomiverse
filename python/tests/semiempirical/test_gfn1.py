"""GFN1-xTB electronic results and evaluator state.

``data/gfn1_open_shell.jsonl`` holds the open-shell GFN1 results of xtb 6.8.0
(103e542), called through its C API at accuracy 1e-4: one molecule and one
electronic temperature per line, input and output together.
"""

from __future__ import annotations

import json
from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
from _semiempirical import (
    _assert_gfn1_empty,
    _assert_gfn1_empty_spectrum,
    _gfn_frame,
    _make_ch4_frame,
    _make_h2_frame,
    _make_water_frame,
)
from atomiverse._binding import _cpp


@pytest.mark.parametrize("z, charge", [(5, 0), (14, 1)], ids=["BH", "SiH+"])
def test_gfn1_boron_silicon_frame(z, charge):
    frame = _gfn_frame([z, 1], np.array([[0.0, 0.0, 0.0], [1.32, 0.06, -0.03]]))
    method = atv.semiempirical.GFN1(charge=charge, electronic_temperature=300)
    forces = method.calc_forces(frame)
    assert forces.shape == (2, 3)
    assert frame.meta["energy"] == method.last_energy()
    np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())
    assert frame["atoms"]["charge"].sum() == pytest.approx(charge, abs=1e-9, rel=0)
    for model in (atv.semiempirical.ALPB, atv.semiempirical.GBSA):
        method.set_solvation(model("water"))
        with pytest.raises(ValueError, match="no solvent parameters for this element"):
            method.calc_energy(frame)
        _assert_gfn1_empty(method)

    lattice = atv.semiempirical.GFN1(boundary=atv.semiempirical.DftbBoundary.lattice)
    with pytest.raises(ValueError, match="cluster boundary"):
        lattice.calc_energy(frame)


def test_gfn1_molecular_dipole():
    method = atv.semiempirical.GFN1()
    lattice = atv.semiempirical.GFN1(boundary=atv.semiempirical.DftbBoundary.lattice)
    with pytest.raises(RuntimeError, match="cluster"):
        lattice.last_dipole()
    with pytest.raises(RuntimeError, match="calc_energy"):
        method.last_dipole()
    frame = _make_h2_frame(0.92)
    frame["atoms"]["atomic_number"][1] = 9
    method.calc_energy(frame)
    saved = method.last_dipole()
    assert saved.shape == (3,) and saved.dtype == np.float64
    saved.fill(np.nan)
    assert np.isfinite(method.last_dipole()).all()
    method.calc_forces(frame)
    assert np.isfinite(method.last_dipole()).all()
    assert np.isnan(saved).all()
    method.set_max_iter(1)
    with pytest.raises(RuntimeError, match="did not converge"):
        method.calc_energy(frame)
    with pytest.raises(RuntimeError, match="calc_energy"):
        method.last_dipole()


@pytest.mark.parametrize("entry", ["calc_energy", "calc_forces", "run"])
@pytest.mark.parametrize(
    "failure, error",
    [("none", TypeError), ("object", RuntimeError), ("atomic_number", RuntimeError), ("units", ValueError)],
)
def test_gfn1_dipole_invalidated_on_frame_error(entry, failure, error):
    method = atv.semiempirical.GFN1()
    target = method
    if entry == "run":
        target = atv.Evaluate(units="metal").set_evaluator(method)
        target.set_neighbor(atv.neighbor.NeighborList(2.0, 0.3))
    evaluate = getattr(target, entry)
    frame = _make_h2_frame(0.92)
    frame.meta["units_style"] = "metal"
    frame["atoms"]["atomic_number"][1] = 9
    evaluate(frame)
    assert np.isfinite(method.last_dipole()).all()

    # Frame borrowing or import can fail before GFN1 starts the solve.
    invalid = _make_h2_frame(0.74)
    if failure == "none":
        invalid = None
    elif failure == "object":
        invalid = object()
    elif failure == "atomic_number":
        invalid["atoms"]["atomic_number"][0] = 119
    else:
        invalid.meta["units_style"] = "unknown"
    with pytest.raises(error):
        evaluate(invalid)
    with pytest.raises(RuntimeError, match="calc_energy"):
        method.last_dipole()

    evaluate(frame)
    assert np.isfinite(method.last_dipole()).all()


def test_gfn1_bond_orders():
    for device in ["cpu", "cuda"] if hasattr(_cpp, "_CudaGFN1") else ["cpu"]:
        method = atv.semiempirical.GFN1(device=device)
        assert method.last_bond_orders().shape == (0, 0)
        frame = _make_h2_frame(0.74)
        assert method.calc_energy(frame).converged
        saved = method.last_bond_orders()
        assert saved.shape == (2, 2) and saved.dtype == np.float64
        assert np.isfinite(saved).all()
        saved[0, 1] = np.nan
        assert np.isfinite(method.last_bond_orders()).all()
        if device == "cpu":
            method.set_solvation(atv.semiempirical.ALPB("water"))
        else:
            method.set_convergence(2e-9)
        assert method.last_bond_orders().shape == (0, 0)
        method.calc_forces(frame)
        assert method.last_bond_orders().shape == (2, 2)
        assert np.isnan(saved[0, 1])
        with pytest.raises(TypeError, match=r"molpy\.Frame"):
            method.calc_energy(None)
        assert method.last_bond_orders().shape == (0, 0)
        method.calc_energy(frame)
        frame["atoms"]["atomic_number"] = np.array([12, 1], dtype=np.uint32)
        with pytest.raises(RuntimeError if device == "cpu" else ValueError, match="unsupported element"):
            method.calc_forces(frame)
        assert method.last_bond_orders().shape == (0, 0)


@pytest.mark.parametrize(
    "failure, error",
    [("none", TypeError), ("object", RuntimeError), ("atomic_number", RuntimeError), ("units", ValueError)],
)
def test_gfn1_bond_orders_invalidated_on_evaluate_import_error(failure, error):
    for device in ["cpu", "cuda"] if hasattr(_cpp, "_CudaGFN1") else ["cpu"]:
        method = atv.semiempirical.GFN1(device=device)
        driver = atv.Evaluate(device=device, units="metal").set_evaluator(method)
        driver.set_neighbor(atv.neighbor.NeighborList(2.0, 0.3))
        frame = _make_h2_frame(0.74)
        frame.meta["units_style"] = "metal"
        driver.run(frame)
        assert method.last_bond_orders().shape == (2, 2)
        invalid = _make_h2_frame(0.92)
        if failure == "none":
            invalid = None
        elif failure == "object":
            invalid = object()
        elif failure == "atomic_number":
            invalid["atoms"]["atomic_number"][0] = 119
        else:
            invalid.meta["units_style"] = "unknown"
        with pytest.raises(error):
            driver.run(invalid)
        empty = method.last_bond_orders()
        driver.run(frame)
        assert method.last_bond_orders().shape == (2, 2)
        assert empty.shape == (0, 0), device


def test_gfn1_open_shell_device():
    for device in ["cpu", "cuda"] if hasattr(_cpp, "_CudaGFN1") else ["cpu"]:
        frame = _gfn_frame([7, 8], np.array([[0.0, 0.0, 0.0], [1.12, 0.23, 0.14]]))
        method = atv.semiempirical.GFN1(device=device, multiplicity=2, electronic_temperature=300)
        assert (method.device, method.multiplicity, method.electronic_temperature) == (device, 2, 300)
        forces = method.calc_forces(frame)
        assert forces.shape == (2, 3)
        assert frame.meta["energy"] == method.last_energy()
        assert frame.meta["units_style"] == "electronic"
        assert method.last_occupations().shape == (8,)
        assert np.isfinite(method.last_entropy())
        np.testing.assert_array_equal(method.last_charges(), frame["atoms"]["charge"])
        with pytest.raises(ValueError, match="multiplicity"):
            atv.semiempirical.GFN1(device=device, multiplicity=3).calc_forces(frame)


_GFN1_OPEN_SHELL = [
    json.loads(line) for line in (Path(__file__).parents[1] / "data/gfn1_open_shell.jsonl").read_text().splitlines()
]


@pytest.mark.parametrize("pin", _GFN1_OPEN_SHELL, ids=lambda p: f"{p['case']}-{p['temperature_K']:g}K")
def test_gfn1_open_shell(pin):
    """Energy, forces, occupations and charges of xtb 6.8.0."""
    hartree, bohr = 27.211386245988, 1 / 1.8897261245650618  # eV, Å
    xyz = np.array(pin["xyz_A"]).reshape(-1, 3)
    frame = _gfn_frame(pin["Z"], xyz)
    kelvin, unpaired = pin["temperature_K"], pin["uhf"]
    method = atv.semiempirical.GFN1(pin["charge"], unpaired + 1, kelvin)
    method.set_convergence(1e-11)
    method.set_max_iter(500)
    forces = method.calc_forces(frame)

    assert method.last_energy() / hartree == pytest.approx(pin["free_energy_Eh"], abs=1e-7)
    np.testing.assert_allclose(
        forces * bohr / hartree,
        -np.array(pin["gradient_Eh_bohr"]).reshape(-1, 3),
        rtol=0,
        atol=1e-6,
    )
    occupations = method.last_occupations()
    # The C API converts the fitted eV levels to Hartree with the 2010 constant.
    np.testing.assert_allclose(
        method.last_orbital_energies(), np.array(pin["eigenvalues_Eh"]) * 27.21138505, rtol=0, atol=1e-4
    )
    np.testing.assert_allclose(occupations, pin["occupations"], rtol=0, atol=1e-5)
    np.testing.assert_allclose(method.last_charges(), pin["charges"], rtol=0, atol=1e-6)
    assert method.last_electron_count() == pytest.approx(sum(pin["occupations"]), abs=1e-9)
    if kelvin == 0:
        pairs = np.count_nonzero(occupations == 2)
        assert occupations.tolist() == [2] * pairs + [1] * unpaired + [0] * (len(occupations) - pairs - unpaired)
        assert method.last_entropy() == 0
    # The reference code's own Boltzmann constant [Hartree/K].
    ts = 3.166808578545117e-6 * hartree * kelvin * method.last_entropy()
    assert method.last_internal_energy() == pytest.approx(method.last_energy() + ts, abs=1e-10)


# xtb 6.8.0 (103e542), xtbout.json "orbital energies / eV" and "HOMO-LUMO gap / eV".
# The water below and the CH3 geometry in gfn1_open_shell.jsonl, --gfn 1 --chrg 0
# --uhf 0 (water) or 1 (CH3) --etemp T --acc 0.0001 --iterations 500 --norestart --grad --json.
_GFN1_LEVELS = {
    ("water", 300): (
        9.31237305,
        [-20.63884255, -16.62329414, -14.93780715, -13.61667517, -4.30430212, -1.37007988, 9.02531367, 12.55538382],
    ),
    ("water", 10000): (
        9.34284106,
        [-20.66414538, -16.64578161, -14.96753018, -13.64998271, -4.30714164, -1.37142142, 9.01363601, 12.54560730],
    ),
    ("ch3", 300): (
        6.40532902,
        [
            -16.68063618,
            -14.28404835,
            -14.18936553,
            -9.89949586,
            -3.49416684,
            -1.73934819,
            -1.71301114,
            7.98519365,
            8.93968963,
            11.36640936,
        ],
    ),
    ("ch3", 10000): (
        6.37350123,
        [
            -16.65115334,
            -14.25527290,
            -14.16417751,
            -9.85510514,
            -3.48160391,
            -1.73374561,
            -1.70032184,
            8.00640848,
            8.96407051,
            11.39540232,
        ],
    ),
}


@pytest.mark.parametrize("case, kelvin", _GFN1_LEVELS)
def test_gfn1_orbital_spectrum(case, kelvin):
    gap, expected = _GFN1_LEVELS[case, kelvin]
    if case == "water":
        frame = _make_water_frame(np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]), 30)
    else:
        pin = next(p for p in _GFN1_OPEN_SHELL if p["case"] == case and p["temperature_K"] == kelvin)
        frame = _gfn_frame(pin["Z"], np.array(pin["xyz_A"]).reshape(-1, 3))
    method = atv.semiempirical.GFN1(multiplicity=2 if case == "ch3" else 1, electronic_temperature=kelvin)
    method.set_max_iter(500)
    method.set_convergence(2e-9)
    assert method.calc_energy(frame).converged
    levels = method.last_orbital_energies()
    assert levels.shape == method.last_occupations().shape == (len(expected),)
    assert np.all(np.diff(levels) >= 0)
    assert method.last_homo_lumo_gap() == levels[4] - levels[3]
    assert method.last_homo_lumo_gap() == pytest.approx(gap, abs=1e-4, rel=0)
    np.testing.assert_allclose(levels, expected, rtol=0, atol=1e-4)
    levels[0] = 42
    assert method.last_orbital_energies()[0] == pytest.approx(expected[0], abs=1e-4, rel=0)
    frame.meta["units_style"] = "real"
    method.calc_forces(frame)
    np.testing.assert_allclose(method.last_orbital_energies(), expected, rtol=0, atol=1e-4)
    assert method.last_homo_lumo_gap() == pytest.approx(gap, abs=1e-4, rel=0)
    assert levels[0] == 42
    if case == "water" and kelvin == 10000:
        # Thermal filling must not move the integer frontier.
        assert method.last_occupations().shape == (8,)
        assert 0 < method.last_occupations()[4] < 1


@pytest.mark.parametrize("charge", [2, -6])
def test_gfn1_gap_requires_both_frontier_levels(charge):
    # H2 has four spatial levels and 2 - charge electrons. Either all
    # levels are empty (no HOMO) or all are doubly occupied (no LUMO).
    method = atv.semiempirical.GFN1(charge=charge)
    assert method.calc_energy(_make_h2_frame(0.74)).converged
    assert method.last_orbital_energies().size == 4
    assert np.isnan(method.last_homo_lumo_gap())


@pytest.mark.parametrize(
    "setter, control, value",
    [("set_convergence", "tol", 1e-10), ("set_mixing", "mix_beta", 0.3), ("set_max_iter", "max_iter", 500)],
)
def test_gfn1_orbital_controls(setter, control, value):
    method = atv.semiempirical.GFN1(electronic_temperature=10000)
    method.calc_energy(_make_ch4_frame())
    levels = method.last_orbital_energies()
    # Tetrahedral symmetry gives a triply degenerate occupied t2 manifold.
    assert levels.size == 12
    np.testing.assert_allclose(levels[1:4], levels[1], atol=1e-10, rtol=0)
    change = getattr(method, setter)
    with pytest.raises(ValueError, match="GFN1"):
        change(0)
    np.testing.assert_array_equal(method.last_orbital_energies(), levels)
    change(getattr(method, control))
    np.testing.assert_array_equal(method.last_orbital_energies(), levels)
    change(value)
    _assert_gfn1_empty(method)


@pytest.mark.parametrize("device", ["cpu", "cuda"] if hasattr(_cpp, "_CudaGFN1") else ["cpu"])
def test_gfn1_electric_field(device):
    method = atv.semiempirical.GFN1(device=device)
    frame = _make_h2_frame(0.74)
    np.testing.assert_array_equal(method.electric_field, (0, 0, 0))
    field = (0.0, 0.0, 0.002)
    method.set_electric_field(field)
    forces = method.calc_forces(frame)
    assert forces.shape == (2, 3)
    for key, column in zip(("fx", "fy", "fz"), forces.T, strict=True):
        np.testing.assert_array_equal(frame["atoms"][key], column)
    np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())
    energy = method.last_energy()
    assert frame.meta["energy"] == energy
    with pytest.raises(ValueError, match="finite"):
        method.set_electric_field((0, np.nan, 0))
    with pytest.raises(TypeError):
        method.set_electric_field((0, 0))
    np.testing.assert_array_equal(method.electric_field, field)
    method.set_electric_field(field)
    assert method.last_energy() == energy
    method.set_electric_field((0, 0, 0))
    if device == "cpu":
        _assert_gfn1_empty(method)
    else:
        assert np.isnan(method.last_energy())
        assert method.last_charges().size == 0
    method.calc_energy(frame)
    assert method.last_energy() != energy


def test_gfn1_orbital_retry():
    method = atv.semiempirical.GFN1(electronic_temperature=10000)
    _assert_gfn1_empty(method)
    frame = _make_ch4_frame()
    method.calc_forces(frame)
    saved = method.last_orbital_energies()
    energy = frame.meta["energy"]
    columns = {name: frame["atoms"][name].copy() for name in ("charge", "fx", "fy", "fz")}
    frame["atoms"]["atomic_number"] = np.array([36, 1, 1, 1, 1], dtype=np.uint32)
    with pytest.raises(RuntimeError, match="unsupported element Z=36"):
        method.calc_forces(frame)
    _assert_gfn1_empty(method)
    assert frame.meta["energy"] == energy
    for key, values in columns.items():
        np.testing.assert_array_equal(frame["atoms"][key], values)
    method.calc_energy(_make_h2_frame(0.74))
    levels = method.last_orbital_energies()
    assert levels.size == 4 and saved.size == 12
    method.calc_energy(_make_h2_frame(1.1))
    assert not np.allclose(levels, method.last_orbital_energies())


def test_gfn1_orbital_result_lifetime():
    for device in ["cpu", "cuda"] if hasattr(_cpp, "_CudaGFN1") else ["cpu"]:
        method = atv.semiempirical.GFN1(device=device)

        _assert_gfn1_empty_spectrum(method)
        frame = _make_h2_frame(0.74)
        for setter, control, value in [
            (method.set_convergence, "tol", 1e-10),
            (method.set_max_iter, "max_iter", 500),
            (method.set_mixing, "mix_beta", 0.3),
        ]:
            method.calc_energy(frame)
            levels = method.last_orbital_energies()
            assert levels.shape == method.last_occupations().shape == (4,)
            assert method.last_homo_lumo_gap() == levels[1] - levels[0]
            setter(getattr(method, control))
            with pytest.raises(ValueError, match="GFN1"):
                setter(0)
            np.testing.assert_array_equal(method.last_orbital_energies(), levels)
            setter(value)
            _assert_gfn1_empty_spectrum(method)
        frame.meta["units_style"] = "real"
        method.calc_forces(frame)
        np.testing.assert_allclose(method.last_orbital_energies(), levels, rtol=1e-9, atol=1e-10)
        levels[0] = 42
        assert method.last_orbital_energies()[0] != 42
        with pytest.raises(TypeError, match=r"molpy\.Frame"):
            method.calc_energy(None)
        _assert_gfn1_empty_spectrum(method)
        method.calc_energy(frame)
        frame["atoms"]["atomic_number"] = np.array([36, 1], dtype=np.uint32)
        with pytest.raises((ValueError, RuntimeError), match="unsupported element Z=36"):
            method.calc_forces(frame)
        _assert_gfn1_empty_spectrum(method)
        assert levels[0] == 42


def test_gfn1_cuda_halogen_frame():
    if not hasattr(_cpp, "_CudaGFN1"):
        with pytest.raises(ValueError, match="CUDA"):
            atv.semiempirical.GFN1(device="cuda")
        return
    xyz = np.array([[0.0, 0.0, 0.0], [1.64, 0.05, -0.02]])
    frame = _gfn_frame([9, 17], xyz)
    method = atv.semiempirical.GFN1(device="cuda", electronic_temperature=300)
    forces = method.calc_forces(frame)
    assert frame.meta["units_style"] == "electronic"
    assert frame.meta["energy"] == method.last_energy()
    assert forces.shape == (2, 3)
    np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]))
    np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())
    with pytest.raises(ValueError, match="unsupported element Z=35"):
        method.calc_energy(_gfn_frame([9, 35], xyz))


def test_gfn1_thermal_water():
    """Compare both public paths on the 10000 K xtb 6.8.0 water pin."""
    xyz = np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    frame = _make_water_frame(xyz, 30)
    cpu = atv.semiempirical.GFN1(electronic_temperature=10000)
    cpu.set_convergence(1e-11)
    cpu.calc_forces(frame)
    # xtb 6.8.0
    assert frame.meta["energy"] == pytest.approx(-5.769281985371722 * 27.211386245988, abs=1e-4)
    assert cpu.last_electron_count() == pytest.approx(8, abs=1e-10)
    assert cpu.last_entropy() > 0
    assert cpu.last_internal_energy() > cpu.last_energy()
    assert cpu.last_occupations()[4] == pytest.approx(0.009681395678579039, abs=1e-5)
    assert cpu.last_charges()[0] == pytest.approx(-0.6628498584879172, abs=1e-5)

    if not hasattr(_cpp, "_CudaGFN1"):
        with pytest.raises(ValueError, match="CUDA"):
            atv.semiempirical.GFN1(device="cuda")
        return
    gpu = atv.semiempirical.GFN1(electronic_temperature=10000, device="cuda")
    gpu.set_convergence(cpu.tol)
    frame = _make_water_frame(xyz, 30)
    forces = cpu.calc_forces(frame)
    other = _make_water_frame(xyz, 30)
    np.testing.assert_allclose(gpu.calc_forces(other), forces, rtol=1e-9, atol=0)
    assert other.meta["energy"] == pytest.approx(frame.meta["energy"], rel=1e-9)
    np.testing.assert_allclose(gpu.last_occupations(), cpu.last_occupations(), atol=1e-10, rtol=0)
    np.testing.assert_allclose(gpu.last_charges(), cpu.last_charges(), atol=1e-10, rtol=0)
    gpu.calc_energy(other)
    assert gpu.last_energy() == pytest.approx(cpu.last_energy(), rel=1e-9)


@pytest.mark.parametrize("failure", ["none", "object", "empty", "missing_z", "unknown_units"])
def test_gfn1_borrowed_evaluate_rejected_frame(failure):
    """A Frame rejected by the bridge must withdraw the borrowed method's spectrum."""
    for device in ["cpu", "cuda"] if hasattr(_cpp, "_CudaGFN1") else ["cpu"]:
        method = atv.semiempirical.GFN1(device=device)
        driver = atv.Evaluate(device=device, units="metal").set_evaluator(method)
        driver.set_neighbor(atv.neighbor.NeighborList(2.0, 0.3))
        frame = _make_h2_frame(0.74)
        frame.meta["units_style"] = "metal"
        driver.run(frame)
        assert method.last_orbital_energies().size == 4
        assert np.isfinite(method.last_homo_lumo_gap())

        bad = _make_h2_frame(0.74)
        if failure == "none":
            bad, error, message = None, TypeError, "Frame|incompatible"
        elif failure == "object":
            bad, error, message = object(), RuntimeError, r"molpy\.Frame"
        elif failure == "empty":
            bad, error, message = molpy.Frame(), RuntimeError, "atoms"
        elif failure == "missing_z":
            del bad["atoms"]["z"]
            error, message = RuntimeError, r"atoms\.z"
        else:
            bad.meta["units_style"] = "unknown"
            error, message = ValueError, "unknown style"
        with pytest.raises(error, match=message):
            driver.run(bad)
        _assert_gfn1_empty_spectrum(method)
        frame.meta["units_style"] = "real"
        driver.run(frame)
        assert method.last_orbital_energies().size == 4
        assert np.isfinite(method.last_homo_lumo_gap())


def test_gfn1_borrowed_evaluate_retry():
    """A rejected SCC trial preserves the Frame. CPU diagnostics clear on failure."""
    xyz = np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    for device in ["cpu", "cuda"] if hasattr(_cpp, "_CudaGFN1") else ["cpu"]:
        frame = _make_water_frame(xyz, 30)
        frame.meta["units_style"] = "metal"
        method = atv.semiempirical.GFN1(electronic_temperature=10000, device=device)
        driver = atv.Evaluate(device=device, units="metal").set_evaluator(method)
        if device == "cuda":
            with pytest.raises(RuntimeError, match="neighbor"):
                driver.build()
        driver.set_neighbor(atv.neighbor.NeighborList(2.0, 0.3))
        method.set_convergence(1e-11)
        driver.run(frame)
        assert method.last_energy() == pytest.approx(frame.meta["energy"])
        assert method.last_scc_residual() <= method.tol
        assert method.last_electron_count() == pytest.approx(8)
        charges = method.last_charges()
        assert charges[0] == pytest.approx(-0.6628498584879172, abs=1e-5)
        assert np.any(frame["atoms"]["fx"])
        if device == "cuda":
            assert np.isfinite(method.last_homo_lumo_gap())
            method.set_max_iter(1)
            frame.meta["energy"] = 42.0
            frame["atoms"]["fx"] = np.full(3, 17.0)
            with pytest.raises(RuntimeError, match="SCC did not converge"):
                driver.run(frame)
            assert frame.meta["energy"] == 42.0
            np.testing.assert_array_equal(frame["atoms"]["fx"], np.full(3, 17.0))
            np.testing.assert_array_equal(method.last_charges(), charges)
            assert method.last_bond_orders().shape == (0, 0)
            _assert_gfn1_empty_spectrum(method)
            method.set_max_iter(250)
        else:
            assert method.last_homo_lumo_gap() == pytest.approx(_GFN1_LEVELS["water", 10000][0], abs=1e-4, rel=0)
            method.set_max_iter(1)
            with pytest.raises(RuntimeError, match=r"SCC did not converge.*tol 1\.0+e-11"):
                method.calc_energy(frame)
            _assert_gfn1_empty(method)
            method.set_max_iter(250)
        del method
        driver.run(frame)
        assert frame.meta["energy"] == pytest.approx(-5.769281985371722 * 27.211386245988, abs=1e-4)
        np.testing.assert_array_equal(frame["atoms"]["x"], xyz[:, 0])
