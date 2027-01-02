"""Integer occupations in molecular GFN2 at zero temperature."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv


def _frame(numbers, xyz):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    for key, column in zip("xyz", np.array(xyz, dtype=float).T, strict=True):
        atoms.insert(key, column.copy())
    frame["atoms"] = atoms
    return frame


# xtb 6.8.0 (103e542) mol.xyz --gfn 2 --chrg 0 --uhf M-1 --etemp 0 --grad
# --acc 0.0001 --iterations 500 --norestart --json. Coordinates in Å.
# energy (second line) × 27.211386245988 eV/Eh, charges in e, and the
# negative gradient × 27.211386245988 × 1.8897261245650618 in eV/Å.
def test_gfn2_open_shell():
    numbers = [6, 1, 1, 1]
    xyz = [[0, 0, 0], [1.09, 0.03, 0.02], [-0.56, 0.94, -0.04], [-0.51, -0.96, 0.05]]
    energy = -96.9223660704571
    charges = [-0.14676193, 0.04781108, 0.04889986, 0.05005099]
    forces = [
        [0.066995096629, 0.175974894917, 0.030212881196],
        [-0.761705362425, -0.022410730316, -0.019747474931],
        [0.413375107241, -0.834993196470, 0.030299262673],
        [0.281335158556, 0.681429031869, -0.040764668938],
    ]
    method = atv.semiempirical.GFN2(charge=0, multiplicity=2)
    method.set_convergence(2e-9)
    method.set_max_iter(500)
    frame = _frame(numbers, xyz)
    np.testing.assert_allclose(method.calc_forces(frame), forces, atol=1e-3, rtol=0)
    published = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
    np.testing.assert_allclose(published, forces, atol=1e-3, rtol=0)
    assert frame.meta["energy"] == pytest.approx(energy, abs=1e-4, rel=0)
    assert method.last_energy() == frame.meta["energy"]
    np.testing.assert_allclose(frame["atoms"]["charge"], charges, atol=1e-4, rtol=0)
    np.testing.assert_allclose(method.last_charges(), charges, atol=1e-4, rtol=0)
    assert method.last_scc_residual() <= method.tol
    fresh = _frame(numbers, xyz)
    result = method.calc_energy(fresh)
    assert result.converged
    assert result.energy_ha * 27.211386245988 == pytest.approx(energy, abs=1e-4, rel=0)
    assert fresh.meta["energy"] == pytest.approx(energy, abs=1e-4, rel=0)
    np.testing.assert_allclose(fresh["atoms"]["charge"], charges, atol=1e-4, rtol=0)


def test_gfn2_multiplicity_is_read_only():
    assert atv.semiempirical.GFN2().multiplicity == 1
    method = atv.semiempirical.GFN2(charge=1, multiplicity=2)
    assert method.multiplicity == 2 and method.charge == 1
    with pytest.raises(AttributeError):
        method.multiplicity = 3
    with pytest.raises(ValueError, match="multiplicity"):
        atv.semiempirical.GFN2(multiplicity=0)


@pytest.mark.parametrize("charge,multiplicity", [(0, 2), (1, 3)])
def test_gfn2_inconsistent_parity(charge, multiplicity):
    frame = _frame([8, 8], [[0, 0, 0], [1.31, 0.19, 0.14]])
    with pytest.raises(ValueError, match="multiplicity"):
        atv.semiempirical.GFN2(charge, multiplicity).calc_energy(frame)


def test_gfn2_spin_scale():
    assert atv.semiempirical.GFN2().spin_scale == 0.0
    method = atv.semiempirical.GFN2(multiplicity=3, spin_scale=1.0)
    assert method.spin_scale == 1.0
    with pytest.raises(AttributeError):
        method.spin_scale = 0.5
    with pytest.raises(ValueError, match="spin_scale"):
        atv.semiempirical.GFN2(boundary=atv.semiempirical.DftbBoundary.lattice, spin_scale=1.0)
    frame = _frame([8, 8], [[0, 0, 0], [1.31, 0.19, 0.14]])
    forces = method.calc_forces(frame)
    assert forces.shape == (2, 3)
    np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"][k] for k in ("fx", "fy", "fz")]))
    np.testing.assert_array_equal(method.last_charges(), frame["atoms"]["charge"])
    # GFN2.CalcForcesMatchesSpinPolarizedMolecules pins this energy in eV.
    assert frame.meta["energy"] == pytest.approx(-215.3911930026614, abs=1e-4, rel=0)


@pytest.mark.parametrize("scale", [0.0, 1.0])
def test_gfn2_spin_spectra_are_independent_copies(scale):
    method = atv.semiempirical.GFN2(multiplicity=3, spin_scale=scale)
    frame = _frame([8, 8], [[0, 0, 0], [1.31, 0.19, 0.14]])
    method.calc_energy(frame)
    alpha = method.last_alpha_orbital_energies()
    beta = method.last_beta_orbital_energies()
    assert alpha.shape == beta.shape == (8,)
    assert not np.shares_memory(alpha, beta)
    assert method.last_alpha_homo_lumo_gap() == alpha[7] - alpha[6]
    assert method.last_beta_homo_lumo_gap() == beta[5] - beta[4]
    alpha[:] = np.nan
    beta[:] = np.nan
    assert np.isfinite(method.last_alpha_orbital_energies()).all()
    assert np.isfinite(method.last_beta_orbital_energies()).all()

    with pytest.raises(ValueError, match="multiplicity"):
        method.calc_energy(_frame([1], [[0, 0, 0]]))
    assert method.last_alpha_orbital_energies().size == method.last_beta_orbital_energies().size == 0
    assert np.isnan(method.last_alpha_homo_lumo_gap())
    assert np.isnan(method.last_beta_homo_lumo_gap())


def test_gfn2_set_spin_polarization():
    method = atv.semiempirical.GFN2(multiplicity=2)
    method.set_spin_polarization(scale=1.0)
    frame = _frame([1], [[0, 0, 0]])
    assert method.calc_forces(frame).shape == (1, 3)
    assert method.last_energy() == frame.meta["energy"]
    np.testing.assert_array_equal(method.last_charges(), frame["atoms"]["charge"])
    with pytest.raises(ValueError, match="finite"):
        method.set_spin_polarization(np.nan)
    assert method.spin_scale == 1.0
    assert method.last_energy() == frame.meta["energy"]
    method.set_spin_polarization(0.0)
    assert method.multiplicity == 2
    assert method.spin_scale == 0.0
    assert np.isnan(method.last_energy())


@pytest.mark.parametrize("origin", [0.0, 5.0, 14.0, -8.0])
@pytest.mark.parametrize("cutoff", [0.1, np.nextafter(0.1, 0.0), 0.09999999999999995])
def test_gfn2_cutoff_uses_input_displacement_on_repeated_passes(origin, cutoff):
    frame = _frame([1, 1], [[origin, 0, 0], [origin + 1, 0, 0]])
    method = atv.semiempirical.GFN2()
    driver = atv.Evaluate(units="nano")
    driver.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.03))
    driver.set_evaluator(method)
    for _ in range(2):
        if cutoff < 0.1:
            with pytest.raises(RuntimeError, match="unwrapped molecule"):
                driver.run(frame)
            assert method.last_scc_iterations() == 0
        else:
            driver.run(frame)
            assert method.last_scc_iterations() > 0
        np.testing.assert_array_equal(frame["atoms"]["x"], [origin, origin + 1])


@pytest.mark.parametrize("stretched", [0.51, 0.500000000000001])
def test_gfn2_converted_cutoff_tracks_wrapped_input_edits(stretched):
    frame = _frame([1, 1], [[19.5, 0, 0], [0.5, 0, 0]])
    columns = {"ix": [0, 1], "iy": [0, 0], "iz": [0, 0], "tag": [87, 3]}
    for key, values in columns.items():
        frame["atoms"].insert(key, np.array(values, dtype=np.int32))
    method = atv.semiempirical.GFN2()
    driver = atv.Evaluate(units="nano")
    driver.set_neighbor(atv.neighbor.NeighborList(0.1, 0.03))
    driver.set_evaluator(method)
    for _ in range(2):
        driver.run(frame)
        for key, values in columns.items():
            np.testing.assert_array_equal(frame["atoms"][key], values)
        np.testing.assert_array_equal(frame["atoms"]["x"], [19.5, 0.5])
    frame["atoms"].insert("x", np.array([19.5, stretched]))
    with pytest.raises(RuntimeError, match="unwrapped molecule"):
        driver.run(frame)
    assert method.last_scc_iterations() == 0


@pytest.mark.parametrize("units, cutoff", [("metal", 1.0), ("nano", 0.1)])
@pytest.mark.parametrize("image", [0, 1])
def test_gfn2_cutoff_ignores_common_image(units, cutoff, image):
    frame = _frame([1, 1], [[0, 0, 0], [1, 0, 0]])
    for key, flag in zip(("ix", "iy", "iz"), (image, 0, 0), strict=True):
        frame["atoms"].insert(key, np.full(2, flag, dtype=np.int32))
    method = atv.semiempirical.GFN2()
    driver = atv.Evaluate(units=units)
    driver.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.3 * cutoff))
    driver.set_evaluator(method)
    driver.run(frame)
    assert method.last_scc_iterations() > 0
    frame["atoms"].insert("x", np.array([0.0, 1.000000000000001]))
    with pytest.raises(RuntimeError, match="unwrapped molecule"):
        driver.run(frame)
    assert method.last_scc_iterations() == 0


@pytest.mark.parametrize(
    "source, run, box, x, y, radius",
    [
        ("electronic", "nano", 20.0, 1.25, 0.0, 0.125),
        ("electronic", "nano", 20.0, 0.75, 1.0, 0.125),
        ("nano", "metal", 2.0, 0.125, 0.0, 1.25),
        ("nano", "metal", 2.0, 0.09375, 0.125, 1.5625),
    ],
)
def test_gfn2_converted_cutoff_accepts_both_orientations_at_equality(source, run, box, x, y, radius):
    frame = _frame([1, 1], [[0, 0, 0], [x, y, 0]])
    frame.meta["units_style"] = source
    frame.box = molpy.Box.cube(box)
    for cutoff in (radius, np.nextafter(radius, 0.0)):
        method = atv.semiempirical.GFN2()
        driver = atv.Evaluate(units=run)
        driver.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.2 * radius))
        driver.set_evaluator(method)
        if cutoff == radius:
            driver.run(frame)
            assert method.last_scc_iterations() > 0
        else:
            with pytest.raises(RuntimeError, match="unwrapped molecule"):
                driver.run(frame)
            assert method.last_scc_iterations() == 0


def test_gfn2_molecular_pairs_reuse_after_incomplete_list():
    frame = _frame([1, 1], [[19.5, 0, 0], [0.5, 0, 0]])
    for key, values in {"ix": [0, 1], "iy": [0, 0], "iz": [0, 0], "tag": [7, 2]}.items():
        frame["atoms"].insert(key, np.array(values, dtype=np.int32))
    method = atv.semiempirical.GFN2()
    forces = method.calc_forces(frame)
    assert forces.shape == (2, 3)
    missing = atv.Evaluate(units="metal")
    missing.set_evaluator(method)
    with pytest.raises(RuntimeError, match="no neighbor list was registered"):
        missing.run(frame)

    driver = atv.Evaluate(units="metal")
    driver.set_neighbor(atv.neighbor.NeighborList(1.1, 0.3))
    driver.set_evaluator(method)
    driver.run(frame)
    assert method.last_energy() == frame.meta["energy"]
    np.testing.assert_allclose(np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")]), forces)
    frame["atoms"].insert("x", np.array([19.5, 1.0]))
    with pytest.raises(RuntimeError, match="NeighborList"):
        driver.run(frame)
    assert np.isnan(method.last_energy())
    assert len(method.last_charges()) == 0
    frame["atoms"].insert("x", np.array([19.5, 0.4]))
    driver.run(frame)
    assert method.last_scc_iterations() > 0
    np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())
