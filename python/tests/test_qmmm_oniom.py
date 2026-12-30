"""Unit checks for borrowed ONIOM engines and low-term ownership."""

import gc
import sys

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL", "ATV_BUILD_POTENTIALS")


def coupling(charged=False):
    return atv.semiempirical.QmmmOniom([atv.potentials.pair.LJTypeCoeff(1, 1, 0.016, 0.69)], 6, charged)


@pytest.mark.parametrize(
    "method", [atv.semiempirical.AM1, atv.semiempirical.RM1, atv.semiempirical.MNDO, atv.semiempirical.PM3]
)
def test_set_evaluator_borrows_method(method):
    term = coupling()
    assert term.set_evaluator(method()) is term
    assert term.device == "cpu"
    assert term.link_scale == pytest.approx(0.709)


def threeob_dftb3():
    method = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob)
    method.set_hubbard_derivatives(atv.semiempirical.k3obHubbardDerivsHa)
    return method


@pytest.mark.parametrize("make", [atv.semiempirical.DFTB0, threeob_dftb3, atv.semiempirical.GFN0])
def test_last_high_energy_is_that_of_the_method(make):
    term = coupling().set_evaluator(make())
    evaluate(term).run(hydrogen(np.ones(2, np.uint64)))
    alone = hydrogen()
    make().calc_energy(alone)
    assert term.last_high_energy() == pytest.approx(alone.meta["energy"], abs=1e-8)


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("pair", [atv.potentials.pair.LJCut(0.016, 0.69, 6), atv.potentials.pair.CoulCut(6)])
def test_set_evaluator_rejects_repeated_low_interaction(first, pair):
    term = coupling(True)
    a, b = (term, pair) if first else (pair, term)
    driver = atv.Evaluate(units="metal").set_evaluator(a)
    with pytest.raises(ValueError, match="owns"):
        driver.set_evaluator(b)


def test_set_evaluator_keeps_independent_coulomb_and_rejects_second_oniom():
    driver = evaluate(coupling())
    driver.set_evaluator(atv.potentials.pair.CoulCut(6))
    with pytest.raises(ValueError, match="only once"):
        driver.set_evaluator(coupling())


def test_set_evaluator_rejects_device_mismatch():
    class OtherDevice:
        device = "cuda"

    with pytest.raises(ValueError, match="same device"):
        atv.Evaluate().set_evaluator(OtherDevice())


def evaluate(term):
    driver = atv.Evaluate(units="metal").set_evaluator(term)
    return driver.set_neighbor(atv.neighbor.NeighborList(6.0, 0.3))


def hydrogen(mask=None):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    atoms.insert("x", np.array([0.0, 0.78]))
    for axis in "yz":
        atoms.insert(axis, np.zeros(2))
    for key in ("atomic_number", "type_id"):
        atoms.insert(key, np.ones(2, np.uint64))
    if mask is not None:
        atoms.insert("qm", mask)
    frame["atoms"] = atoms
    return frame


def test_run_requires_low_charges():
    driver = evaluate(coupling(True).set_evaluator(atv.semiempirical.AM1()))
    with pytest.raises(RuntimeError, match="charge column"):
        driver.run(hydrogen())


def test_run_requires_engine():
    with pytest.raises(RuntimeError, match="set_evaluator"):
        evaluate(coupling()).run(hydrogen())


@pytest.mark.parametrize(
    "mask,reason",
    [
        (None, "column missing"),
        (np.zeros(2, np.uint64), "all-zero"),
        (np.array([1, 2], np.uint64), "largest allowed value"),
        (np.ones(2), "dtype|UInt"),
    ],
)
def test_run_requires_valid_mask(mask, reason):
    driver = evaluate(coupling().set_evaluator(atv.semiempirical.AM1()))
    with pytest.raises((RuntimeError, ValueError), match=reason):
        driver.run(hydrogen(mask))


@needs("ATV_BUILD_HF")
def test_run_keeps_rhf_and_evaluator_alive():
    frame = hydrogen(np.ones(2, np.uint64))
    driver = evaluate(coupling().set_evaluator(atv.scf.RHF("STO-3G", tol=1e-12)))
    gc.collect()
    driver.run(frame)
    energy = frame.meta["energy"]
    assert energy < 0
    driver.run(frame)
    assert frame.meta["energy"] == pytest.approx(energy, abs=1e-10)
    np.testing.assert_array_equal(frame["atoms"]["qm"], [1, 1])


@needs("ATV_BUILD_HF")
def test_set_middle_evaluators_rejects_aliases_and_mismatched_basis():
    high, middle = atv.scf.RHF("6-31G"), atv.scf.RHF("STO-3G")
    term = coupling().set_evaluator(high)
    for pair in ((high, middle), (middle, middle), (middle, high)):
        with pytest.raises(ValueError, match="distinct"):
            term.set_middle_evaluators(*pair)
    with pytest.raises(ValueError, match="Hamiltonians"):
        term.set_middle_evaluators(middle, atv.scf.RHF("6-31G"))
    assert term.set_middle_evaluators(middle, atv.scf.RHF("STO-3G", charge=2)) is term
    with pytest.raises(ValueError, match="owns"):
        atv.Evaluate(units="metal").set_evaluator(term).set_evaluator(atv.potentials.pair.LJCut(1, 1, 6))


@needs("ATV_BUILD_HF")
@pytest.mark.parametrize(
    "mask,reason",
    [
        (None, "qm_intermediate"),
        ([0, 0], "nested"),
        ([0, 1], "nested"),
        ([1, 2], "largest allowed value"),
    ],
)
def test_run_validates_intermediate_before_preparing_engines(mask, reason):
    frame = hydrogen(np.ones(2, np.uint64))
    if mask is not None:
        frame["atoms"].insert("qm_intermediate", np.array(mask, np.uint64))
    term = coupling().set_evaluator(atv.scf.RHF("6-31G"))
    driver = evaluate(term)
    term.set_middle_evaluators(atv.scf.RHF("STO-3G"), atv.scf.RHF("STO-3G"))
    gc.collect()
    with pytest.raises((ValueError, RuntimeError), match=reason):
        driver.run(frame)


def test_run_rejects_intermediate_without_middle_engines():
    frame = hydrogen(np.ones(2, np.uint64))
    frame["atoms"].insert("qm_intermediate", np.ones(2, np.uint64))
    with pytest.raises(RuntimeError, match="unsupported column"):
        evaluate(coupling().set_evaluator(atv.semiempirical.AM1())).run(frame)


@needs("ATV_BUILD_HF")
def test_set_middle_evaluators_retains_both_borrowed_objects():
    intermediate, model = atv.scf.RHF("STO-3G"), atv.scf.RHF("STO-3G")
    before = sys.getrefcount(intermediate), sys.getrefcount(model)
    term = coupling().set_middle_evaluators(intermediate, model)
    assert sys.getrefcount(intermediate) > before[0]
    assert sys.getrefcount(model) > before[1]
    del term
    gc.collect()
    assert (sys.getrefcount(intermediate), sys.getrefcount(model)) == before


@needs("ATV_BUILD_HF")
@pytest.mark.parametrize("image", ["wrapped", "whole", "partner", "both", 1, -1, 2, -2, 3, -3])
def test_run_periodic_oniom(image):
    # PySCF 2.15.1, neutral singlet RHF/STO-3G, MINAO, 100 cycles, 1e-11 Eh,
    # conv_tol_grad=1e-8. Input in bohr from whole H, O and O + 0.709 (C - O).
    # kernel() and -grad.kernel(), distributing the cap force to O and C.
    # OpenMM 8.6.1.dev-b399af4 Reference, CutoffPeriodic on all six and on H,O.
    # Dielectric 1, no exceptions, switch or tail. Match metal Coulomb constant
    # by scaling charges. Add Kqiqj/rc - LJ(rc) per included pair to State energy.
    # Total = high + real - model, including State forces with the same signs.
    lattice = np.array([[16.0, 0, 0], [3.0, 17, 0], [-2.0, 2, 18]])
    xyz = np.array(
        [
            [0.69, 0.76, 0.46],
            [-0.15, 0.4, 0.12],
            [-0.90, 1.43, -0.35],
            [1.65, -1.55, 1.8],
            [-2.3, -0.6, 0.8],
            [6.0, 4.0, 2.0],
        ]
    )
    if image == "wrapped":
        xyz = ((xyz @ np.linalg.inv(lattice)) % 1) @ lattice
    elif image == "partner":
        xyz[2] += lattice[2]
    elif image == "both":
        xyz[1] -= lattice[1]
        xyz[2] += lattice[0] + lattice[2]
    elif image != "whole":
        xyz[1] += np.sign(image) * lattice[abs(image) - 1]
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.from_lengths_tilts([16.0, 17.0, 18.0], [3.0, -2.0, 2.0])
    atoms = molpy.Block()
    for axis, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, column.copy())
    atoms.insert("tag", np.arange(1, 7, dtype=np.int32))
    atoms.insert("atomic_number", np.array([1, 8, 6, 18, 18, 18], np.uint64))
    atoms.insert("type_id", np.array([1, 2, 3, 4, 4, 4], np.uint64))
    atoms.insert("qm", np.array([1, 1, 0, 0, 0, 0], np.uint64))
    atoms.insert("charge", np.array([0.24, -0.41, 0.19, -0.15, 0.09, 0.04]))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    for key, value in {"atomi": 1, "atomj": 2, "type_id": 1}.items():
        bonds.insert(key, np.array([value], np.uint64))
    frame["bonds"] = bonds
    coeff = atv.potentials.pair.LJTypeCoeff
    lj = [coeff(1, 1, 0.006, 0.68), coeff(2, 2, 0.011, 0.92), coeff(3, 3, 0.009, 1.12), coeff(4, 4, 0.014, 1.45)]
    rhf = atv.scf.RHF("STO-3G", tol=1e-11, max_iter=100)
    rhf.set_convergence(1e-11, residual=1e-8)
    term = atv.semiempirical.QmmmOniom(lj, 5.5, with_coulomb=True).set_evaluator(rhf)
    driver = atv.Evaluate(units="metal").set_evaluator(term)
    driver.set_neighbor(atv.neighbor.NeighborList(5.5, 0.3)).run(frame)
    assert term.last_n_links() == 1
    assert term.last_low_real_energy() == pytest.approx(-2.0187962751743926, rel=1e-8)
    assert term.last_low_model_energy() == pytest.approx(-1.4600106023998118, rel=1e-8)
    hartree = 27.211386245988
    assert term.last_high_energy() / hartree == pytest.approx(-74.962189177245, abs=1e-8)
    assert frame.meta["energy"] / hartree == pytest.approx(-74.98272417196092, abs=1e-8)
    order = np.argsort(frame["atoms"]["tag"])
    forces = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])[order]
    forces /= hartree * 1.8897261245650618
    expected = [
        [0.00730076118009214, 0.021095885955659296, 0.0007571195133316464],
        [-0.01217704349887632, -0.038435001389164045, -0.00010160495791219915],
        [0.0038498284523522403, 0.017126067415299366, -0.0006469496200847808],
        [0.00013832782292255236, 0.00025766865936836, 0.00009355663694707544],
        [0.0008881260435078276, -0.00004462064116553295, -0.00010212157228143639],
        [0, 0, 0],
    ]
    np.testing.assert_allclose(forces, expected, atol=1e-6, rtol=0)
    np.testing.assert_allclose(forces[3:], expected[3:], atol=1e-14, rtol=1e-8)


@needs("ATV_BUILD_MINIMIZER")
def test_minimize_rejects_oniom_stress():
    frame = hydrogen(np.ones(2, np.uint64))
    frame.box = molpy.Box.cube(16.0)
    term = coupling().set_evaluator(atv.semiempirical.AM1())
    driver = atv.minimizer.Minimize(units="metal")
    driver.set_evaluator(term)
    driver.set_neighbor(atv.neighbor.NeighborList(6.0, 0.3))
    driver.set_optimizer(atv.minimizer.LBFGS())
    driver.add_criterion(atv.minimizer.StressConverged())
    with pytest.raises(RuntimeError, match=r"QmmmOniom.*virial"):
        driver.run(frame, 0)


@needs("ATV_BUILD_MINIMIZER", "ATV_BUILD_HF")
@pytest.mark.parametrize("n,lock_x", [(2, False), (5, False), (2, True)])
def test_minimize_imports_both_oniom_masks(n, lock_x):
    # Two H2 molecules, the first across the face, and an outer classical H.
    # The two-site case retains exact cancellation of the middle layers.
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(16.0)
    atoms = molpy.Block()
    atoms.insert("x", np.array([0.0, 15.22, 3.0, 2.22, 5.0][:n]))
    for axis in "yz":
        atoms.insert(axis, np.zeros(n))
    for key in ("atomic_number", "type_id"):
        atoms.insert(key, np.ones(n, np.uint64))
    atoms.insert("tag", np.arange(1, n + 1, dtype=np.int32))
    atoms.insert("qm", (np.arange(n) < 2).astype(np.uint64))
    atoms.insert("qm_intermediate", (np.arange(n) < 4).astype(np.uint64))
    frame["atoms"] = atoms
    term = coupling().set_evaluator(atv.scf.RHF("STO-3G"))
    driver = atv.minimizer.Minimize(units="metal").set_optimizer(atv.minimizer.LBFGS())
    driver.set_evaluator(term)
    term.set_middle_evaluators(atv.scf.RHF("STO-3G"), atv.scf.RHF("STO-3G"))
    driver.set_neighbor(atv.neighbor.NeighborList(6.0, 0.3))
    if lock_x:
        axes = molpy.Block()
        for key, value in {"tag": 1, "fixed_x": 1, "fixed_y": 0, "fixed_z": 0}.items():
            axes.insert(key, np.array([value], np.int32))
        frame["fixed_axes"] = axes
    driver.run(frame, 1 if lock_x else 0)
    assert term.last_high_energy() < 0
    if n == 2:
        assert frame.meta["energy"] == pytest.approx(term.last_high_energy(), abs=1e-10)
    else:
        # Six minimum-image pairs in the intermediate layer, LJ shifted at 6 Å.
        r = np.array([0.78, 0.78, 2.22, 3.0, 3.0, 3.78])
        s6 = (0.69 / r) ** 6
        cut6 = (0.69 / 6) ** 6
        expected = 4 * 0.016 * np.sum(s6**2 - s6 - (cut6**2 - cut6))
        assert term.last_low_intermediate_energy() == pytest.approx(expected, rel=1e-8)
    order = np.argsort(frame["atoms"]["tag"])
    if lock_x:
        x = frame["atoms"]["x"][order]
        assert x[0] == 0.0
        assert x[1] != 15.22
    np.testing.assert_array_equal(frame["atoms"]["qm"][order], [1, 1, 0, 0, 0][:n])
    np.testing.assert_array_equal(frame["atoms"]["qm_intermediate"][order], [1, 1, 1, 1, 0][:n])


@needs("ATV_BUILD_MINIMIZER")
def test_minimize_requires_oniom_charges():
    term = coupling(True).set_evaluator(atv.semiempirical.AM1())
    driver = atv.minimizer.Minimize(units="metal").set_optimizer(atv.minimizer.LBFGS())
    driver.set_evaluator(term)
    with pytest.raises(ValueError, match="only once"):
        driver.set_evaluator(coupling())
    driver.set_neighbor(atv.neighbor.NeighborList(6.0, 0.3))
    with pytest.raises(RuntimeError, match="charge"):
        driver.run(hydrogen(np.ones(2, np.uint64)), 0)
