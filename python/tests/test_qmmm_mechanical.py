"""Public Evaluate ownership and mechanical region import."""

import gc

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import needs

pytestmark = needs("ATV_BUILD_HF", "ATV_BUILD_SEMIEMPIRICAL", "ATV_BUILD_POTENTIALS")


def helium(mask, omit=None):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    for key, values in {"x": [0.0, 3.0], "y": [0.0, 0.0], "z": [0.0, 0.0], "charge": [0.2, -0.2]}.items():
        if key != omit:
            atoms.insert(key, np.array(values))
    if omit != "atomic_number":
        atoms.insert("atomic_number", np.array([2, 2], np.uint64))
    if omit != "type_id":
        atoms.insert("type_id", np.array([1, 1], np.uint64))
    if mask is not None:
        atoms.insert("qm", np.array(mask))
    frame["atoms"] = atoms
    return frame


def evaluate(term):
    driver = atv.Evaluate(units="metal").set_evaluator(term)
    return driver.set_neighbor(atv.neighbor.NeighborList(5.0, 0.3))


def test_evaluate_retains_method_and_coupling():
    frame = helium(np.array([1, 0], np.uint64))
    coupling = atv.scf.QmmmMechanical([atv.potentials.pair.LJTypeCoeff(1, 1, 0.001, 2.0)], 5.0)
    coupling.set_evaluator(atv.scf.RHF("STO-3G"))
    driver = evaluate(coupling)
    gc.collect()
    driver.run(frame)
    assert coupling.last_n_links() == 0
    assert coupling.last_coul_energy() < 0
    total = coupling.last_mm_energy() + coupling.last_qm_energy()
    del coupling
    gc.collect()
    driver.run(frame)
    assert frame.meta["energy"] == pytest.approx(total)


def test_evaluate_requires_neighbor_list():
    coupling = atv.scf.QmmmMechanical([], 5.0)
    coupling.set_evaluator(atv.scf.RHF("STO-3G"))
    with pytest.raises(RuntimeError, match="no neighbor list was registered"):
        atv.Evaluate(units="metal").set_evaluator(coupling).run(helium(np.array([1, 0], np.uint64)))


@pytest.mark.parametrize("mask", [None, np.array([0, 0], np.uint64), np.array([2, 0], np.uint64), [1.0, 0.0]])
def test_evaluate_rejects_invalid_mask(mask):
    coupling = atv.scf.QmmmMechanical([], 5.0)
    coupling.set_evaluator(atv.scf.RHF("STO-3G"))
    with pytest.raises(RuntimeError, match=r"qm|Qm|dtype"):
        evaluate(coupling).run(helium(mask))


@pytest.mark.parametrize("field", ["x", "y", "z", "charge"])
@pytest.mark.parametrize("row", [0, 1])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_evaluate_rejects_nonfinite_mechanical_inputs(field, row, value):
    frame = helium(np.array([1, 0], np.uint64))
    values = frame["atoms"][field].copy()
    values[row] = value
    frame["atoms"].insert(field, values)
    coupling = atv.scf.QmmmMechanical([], 5.0)
    coupling.set_evaluator(atv.scf.RHF("STO-3G"))
    with pytest.raises(ValueError, match=rf"atoms\.{field} must be finite at row {row}"):
        evaluate(coupling).run(frame)


def test_evaluate_rejects_duplicate_tags_without_topology():
    frame = helium(np.array([1, 0], np.uint64))
    frame["atoms"].insert("tag", np.array([7, 7], np.int32))
    coupling = atv.scf.QmmmMechanical([], 5.0)
    coupling.set_evaluator(atv.scf.RHF("STO-3G"))
    with pytest.raises(RuntimeError, match="duplicate atom tag"):
        evaluate(coupling).run(frame)


def test_other_evaluations_keep_strict_schema():
    with pytest.raises(RuntimeError, match=r"unsupported column 'atoms\.qm'"):
        atv.Evaluate(units="metal").set_evaluator(atv.scf.RHF("STO-3G")).run(helium(np.array([1, 0], np.uint64)))


def capped_frame(host, partner, charge):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    atoms.insert("x", np.array([0.5, host, partner]))
    atoms.insert("y", np.array([0.7, 0.0, 0.0]))
    atoms.insert("z", np.zeros(3))
    atoms.insert("charge", np.array([0.0, charge, -charge]))
    atoms.insert("atomic_number", np.array([2, 1, 1], np.uint64))
    atoms.insert("type_id", np.ones(3, np.uint64))
    atoms.insert("qm", np.array([1, 1, 0], np.uint64))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    for key, value in {"atomi": 1, "atomj": 2, "type_id": 1}.items():
        bonds.insert(key, np.array([value], np.uint64))
    frame["bonds"] = bonds
    return frame


# Reconstructing 0.1 relative to the 0.5 anchor changes its last bits.
@pytest.mark.parametrize("host,partner", [(1.5, 1.5), (1.5, 21.5), (0.1, 0.1), (0.1, 20.1)])
@pytest.mark.parametrize("lj", [False, True])
def test_evaluate_rejects_zero_length_link_before_rhf(host, partner, lj):
    frame = capped_frame(host, partner, 0.0)
    coeffs = [atv.potentials.pair.LJTypeCoeff(1, 1, 0.001, 2.0)] if lj else []
    coupling = atv.scf.QmmmMechanical(coeffs, 5.0)
    coupling.set_evaluator(atv.scf.RHF("STO-3G"))
    with pytest.raises(ValueError, match="zero-length link bond at QM row 1 and MM row 2"):
        evaluate(coupling).run(frame)


def test_evaluate_preserves_capped_geometry_across_periodic_images():
    # The QM hydrogen hosts the cap. Move each endpoint independently.
    for host, partner in [(1.5, 2.5), (-18.5, -17.5), (1.5, 22.5), (-18.5, 2.5)]:
        frame = capped_frame(host, partner, 0.1)
        # Start every image from the same SCF guess.
        coupling = atv.scf.QmmmMechanical([], 5.0)
        coupling.set_evaluator(atv.scf.RHF("STO-3G", tol=1e-12))
        evaluate(coupling).run(frame)
        assert coupling.last_n_links() == 1
        result = np.hstack(
            [
                coupling.last_qm_energy(),
                coupling.last_coul_energy(),
                *(frame["atoms"][axis] for axis in ("fx", "fy", "fz")),
            ]
        )
        if (host, partner) == (1.5, 2.5):
            reference = result
        else:
            np.testing.assert_allclose(result, reference, rtol=1e-12, atol=1e-12)


def test_evaluate_preserves_distinct_image_columns():
    frame = helium(np.array([1, 0], np.uint64))
    images = {"ix": [-1, 2], "iy": [3, -4], "iz": [5, -6]}
    for key, values in images.items():
        frame["atoms"].insert(key, np.array(values, np.int32))
    coupling = atv.scf.QmmmMechanical([], 5.0)
    coupling.set_evaluator(atv.scf.RHF("STO-3G"))
    evaluate(coupling).run(frame)
    for key, values in images.items():
        np.testing.assert_array_equal(frame["atoms"][key], values)


def test_evaluate_refreshes_borrowed_inputs_between_calls():
    frame = helium(np.array([1, 0], np.uint64))
    coupling = atv.scf.QmmmMechanical([], 5.0)
    coupling.set_evaluator(atv.scf.RHF("STO-3G"))
    driver = evaluate(coupling)
    driver.run(frame)
    energy = coupling.last_coul_energy()
    frame["atoms"].insert("x", np.array([0.0, 4.0]))
    frame["atoms"].insert("charge", np.array([0.2, 0.4]))
    driver.run(frame)
    assert coupling.last_coul_energy() == pytest.approx(-1.5 * energy)


@pytest.fixture
def mechanical_minimize():
    from atomiverse.minimizer import LBFGS, Minimize

    driver = Minimize(units="metal")
    driver.set_optimizer(LBFGS())
    coupling = atv.scf.QmmmMechanical([], 5.0)
    coupling.set_evaluator(atv.scf.RHF("STO-3G"))
    return driver.set_evaluator(coupling).set_neighbor(atv.neighbor.NeighborList(5.0, 0.3))


@needs("ATV_BUILD_MINIMIZER")
def test_minimize_retains_coupling_and_refreshes_frame(mechanical_minimize):
    frame = helium(np.array([1, 0], np.uint64))
    frame["atoms"].insert("fixed", np.array([0, 1], np.int32))
    gc.collect()
    mechanical_minimize.run(frame, 0)
    energy = frame.meta["energy"]
    assert frame["atoms"]["fx"][0] > 0
    frame["atoms"]["x"][0] = 0.2
    mechanical_minimize.run(frame, 0)
    assert frame.meta["energy"] < energy
    np.testing.assert_array_equal(frame["atoms"]["fixed"], [0, 1])
    np.testing.assert_array_equal(frame["atoms"]["qm"], [1, 0])


@needs("ATV_BUILD_MINIMIZER")
@pytest.mark.parametrize("field", ["type_id", "atomic_number", "charge", "qm", "invalid"])
def test_minimize_requires_mechanical_columns(mechanical_minimize, field):
    mask = None if field == "qm" else np.array([2 if field == "invalid" else 1, 0], np.uint64)
    with pytest.raises(RuntimeError, match="qm" if field == "invalid" else field):
        mechanical_minimize.run(helium(mask, field), 0)


@needs("ATV_BUILD_MINIMIZER")
def test_minimize_rejects_unrequested_qm():
    from atomiverse.minimizer import LBFGS, Minimize

    driver = Minimize(units="metal")
    driver.set_optimizer(LBFGS())
    driver.set_evaluator(atv.scf.RHF("STO-3G"))
    with pytest.raises(RuntimeError, match=r"unsupported column 'atoms\.qm'"):
        driver.run(helium(np.array([1, 0], np.uint64)), 0)


@needs("ATV_BUILD_MINIMIZER")
@pytest.mark.parametrize(
    "optimizer,criterion",
    [
        ("IsotropicCellRelax", "PressureConverged"),
        ("IsotropicCellRelax", None),
        ("AnisotropicCellRelax", None),
        ("TriclinicCellRelax", None),
        ("JointIsotropicRelax", None),
        ("LBFGS", "PressureConverged"),
        ("LBFGS", "StressConverged"),
    ],
)
def test_minimize_rejects_mechanical_virial_consumers(optimizer, criterion):
    from atomiverse import minimizer

    frame = helium(np.array([1, 0], np.uint64))
    frame.box = molpy.Box.cube(12.0)
    coupling = atv.scf.QmmmMechanical([], 5.0)
    coupling.set_evaluator(atv.scf.RHF("STO-3G"))
    driver = minimizer.Minimize(units="metal")
    driver.set_evaluator(coupling)
    driver.set_neighbor(atv.neighbor.NeighborList(5.0, 0.3))
    driver.set_optimizer(getattr(minimizer, optimizer)())
    if criterion:
        driver.add_criterion(getattr(minimizer, criterion)())
    with pytest.raises(RuntimeError, match=r"QmmmMechanical.*virial"):
        driver.run(frame, 0)
    assert coupling.last_coul_energy() == 0.0


# PySCF 2.15.1, Cartesian STO-3G, neutral singlet PBE, MINAO, level 3,
# small_rho_cutoff=0, grid_response=True. In Bohr the third nucleus is
# O + 0.65 * (M - O). kernel() and -nuc_grad_method().kernel() with the
# cap force split 35:65 between rows 0 and 2 (Eh and Eh/bohr).
_EV = 27.211386245988
_BOHR = 1.8897261245650618
_VACUUM = -75.22460075304066
_PROJECTED = np.array(
    [
        [-0.07369472267441513, -0.0643297133849853, 0.0018161371776693018],
        [0.0965351951855542, 0.013655549026115321, -0.017088653965628087],
        [-0.02284047251113675, 0.05067416435886698, 0.015272516787957675],
        [0, 0, 0],
    ]
)

# OpenMM 8.6.1.dev-b399af4 Reference, NonbondedForce NoCutoff. Only
# (0, 1) x (2, 3) retained, no dispersion correction. getState energies
# and forces in eV and eV/Å, LJ shifted at 5 Å, sigma=1.24 Å, epsilon=0.0017 eV.
# Charge scale sqrt(8.9875517923e9 * 4 pi * 8.8541878128e-12) matches metal units.
_CHARGES = [-0.38, 0.21, 0.29, -0.17]
_LJ = -0.002294005685191973
_COUL = -0.4937007998073992
_LJ_FORCE = np.array(
    [
        [-0.0007515807962914625, 0.0025695957278581245, 0.0007278202729764568],
        [-0.0011865302952052828, 0.0009995503549792655, 0.0006092080349488964],
        [0.002120328223379419, -0.003714992645083379, -0.0012116226065130424],
        [-0.00018221713188267352, 0.00014584656224598928, -0.00012540570141231095],
    ]
)
_COUL_FORCE = np.array(
    [
        [-0.2926146805273235, 0.7196692680577634, 0.1476114479846409],
        [0.24471935533867645, -0.21118772688117102, -0.03491729711796427],
        [0.0154835038018847, -0.5135905635140366, -0.11017277986656425],
        [0.03241182138676232, 0.005109022337444297, -0.00252137100011238],
    ]
)


def capped_water(charges):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    xyz = np.array([[0, 0, 0], [0.91, 0.23, -0.14], [-0.42, 1.36, 0.37], [2.54, -1.26, 1.13]], dtype=float)
    for axis, values in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, values.copy())
    atoms.insert("atomic_number", np.array([8, 1, 6, 6], np.uint64))
    atoms.insert("type_id", np.ones(4, np.uint64))
    atoms.insert("qm", np.array([1, 1, 0, 0], np.uint64))
    atoms.insert("charge", np.array(charges))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    for key, value in {"atomi": 0, "atomj": 2, "type_id": 1}.items():
        bonds.insert(key, np.array([value], np.uint64))
    frame["bonds"] = bonds
    return frame


def pbe():
    ks = atv.scf.RKS("STO-3G", "PBE", tol=1e-11, max_iter=100)
    ks.set_init_guess("minao")
    ks.set_convergence(1e-11, residual=1e-8)
    ks.set_grid("Fine")
    return ks


def forces(frame):
    return np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])


def test_rks_vacuum_and_classical_cross_terms():
    lj = [atv.potentials.pair.LJTypeCoeff(1, 1, 0.0017, 1.24)]
    for coeffs, charges, energy, increment in (
        ([], np.zeros(4), 0.0, np.zeros((4, 3))),
        (lj, np.zeros(4), _LJ, _LJ_FORCE),
        ([], _CHARGES, _COUL, _COUL_FORCE),
        (lj, _CHARGES, _LJ + _COUL, _LJ_FORCE + _COUL_FORCE),
    ):
        frame = capped_water(charges)
        term = atv.scf.QmmmMechanical(coeffs, 5.0)
        term.set_link_scale(0.65)
        term.set_evaluator(pbe())
        gc.collect()
        evaluate(term).run(frame)
        assert term.last_n_links() == 1
        assert term.last_qm_energy() / _EV == pytest.approx(_VACUUM, abs=1e-8)
        assert term.last_coul_energy() == pytest.approx(_COUL if np.any(charges) else 0.0, rel=1e-8)
        assert term.last_mm_energy() == pytest.approx(energy, rel=1e-8)
        assert frame.meta["energy"] / _EV == pytest.approx(_VACUUM + energy / _EV, abs=1e-8)
        actual = forces(frame)
        np.testing.assert_allclose(actual / (_EV * _BOHR), _PROJECTED + increment / (_EV * _BOHR), rtol=0, atol=1e-6)
        if not coeffs and not np.any(charges):
            vacuum = actual
        else:
            np.testing.assert_allclose(actual - vacuum, increment, rtol=1e-8, atol=0)


def test_rks_mechanical_clears_electrostatic_sites():
    ks = pbe()
    embedded = atv.scf.QmmmElectrostatic([], 5.0, 5.0)
    embedded.set_link_scale(0.65)
    embedded.set_evaluator(ks)
    evaluate(embedded).run(capped_water([0.0, 0.0, 0.0, -0.17]))
    assert abs(embedded.last_qm_energy() / _EV - _VACUUM) > 1e-5

    term = atv.scf.QmmmMechanical([], 5.0)
    term.set_link_scale(0.65)
    term.set_evaluator(ks)
    driver = evaluate(term)
    frame = capped_water(np.zeros(4))
    driver.run(frame)
    vacuum = forces(frame)
    assert term.last_qm_energy() / _EV == pytest.approx(_VACUUM, abs=1e-8)
    np.testing.assert_allclose(vacuum / (_EV * _BOHR), _PROJECTED, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(vacuum[3], 0.0)
    frame["atoms"].insert("charge", np.array(_CHARGES))
    driver.run(frame)
    charged = forces(frame)
    assert term.last_coul_energy() == pytest.approx(_COUL, rel=1e-8)
    frame["atoms"]["charge"][3] *= -1
    driver.run(frame)
    assert term.last_qm_energy() / _EV == pytest.approx(_VACUUM, abs=1e-8)
    np.testing.assert_allclose(forces(frame)[3] - charged[3], -2 * _COUL_FORCE[3], rtol=1e-8, atol=0)
