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
    atv.Evaluate(units="metal").set_evaluator(term).run(hydrogen(np.ones(2, np.uint64)))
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
    driver = atv.Evaluate(units="metal").set_evaluator(coupling())
    driver.set_evaluator(atv.potentials.pair.CoulCut(6))
    with pytest.raises(ValueError, match="only once"):
        driver.set_evaluator(coupling())


def test_set_evaluator_rejects_device_mismatch():
    class OtherDevice:
        device = "cuda"

    with pytest.raises(ValueError, match="same device"):
        atv.Evaluate().set_evaluator(OtherDevice())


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
    driver = atv.Evaluate(units="metal").set_evaluator(coupling(True).set_evaluator(atv.semiempirical.AM1()))
    with pytest.raises(RuntimeError, match="charge column"):
        driver.run(hydrogen())


def test_run_requires_engine():
    with pytest.raises(RuntimeError, match="set_evaluator"):
        atv.Evaluate(units="metal").set_evaluator(coupling()).run(hydrogen())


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
    driver = atv.Evaluate(units="metal").set_evaluator(coupling().set_evaluator(atv.semiempirical.AM1()))
    with pytest.raises((RuntimeError, ValueError), match=reason):
        driver.run(hydrogen(mask))


@needs("ATV_BUILD_HF")
def test_run_keeps_rhf_and_evaluator_alive():
    frame = hydrogen(np.ones(2, np.uint64))
    driver = atv.Evaluate(units="metal").set_evaluator(coupling().set_evaluator(atv.scf.RHF("STO-3G", tol=1e-12)))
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
    driver = atv.Evaluate(units="metal").set_evaluator(term)
    term.set_middle_evaluators(atv.scf.RHF("STO-3G"), atv.scf.RHF("STO-3G"))
    gc.collect()
    with pytest.raises((ValueError, RuntimeError), match=reason):
        driver.run(frame)


def test_run_rejects_intermediate_without_middle_engines():
    frame = hydrogen(np.ones(2, np.uint64))
    frame["atoms"].insert("qm_intermediate", np.ones(2, np.uint64))
    with pytest.raises(RuntimeError, match="unsupported column"):
        atv.Evaluate(units="metal").set_evaluator(coupling().set_evaluator(atv.semiempirical.AM1())).run(frame)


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
