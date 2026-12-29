"""Ownership and Frame contract of the electrostatic Evaluate component."""

import gc

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import needs

pytestmark = needs("ATV_BUILD_HF")


def helium_pair(**changes):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    columns = {
        "x": [0.0, 2.0],
        "y": [0.0, 0.0],
        "z": [0.0, 0.0],
        "charge": [0.0, 0.5],
        "type_id": np.ones(2, np.uint64),
        "atomic_number": np.array([2, 2], np.uint64),
        "qm": np.array([1, 0], np.uint64),
    }
    for key, values in (columns | changes).items():
        if values is not None:
            atoms.insert(key, np.asarray(values))
    frame["atoms"] = atoms
    return frame


def evaluate(term):
    driver = atv.Evaluate(units="metal").set_evaluator(term)
    return driver.set_neighbor(atv.neighbor.NeighborList(5.0, 0.3))


@pytest.mark.parametrize("method", ["RHF", "RKS", "NuclearSiteEvaluator"])
def test_evaluate_retains_engine_and_coupling(method):
    term = atv.scf.QmmmElectrostatic([], lj_cutoff=5, embed_cutoff=3)
    if method == "RHF":
        term.set_evaluator(atv.scf.RHF("STO-3G"))
    elif method == "RKS":
        term.set_evaluator(atv.scf.RKS("STO-3G", "LSDA"))
    else:
        term.set_evaluator(atv.scf.NuclearSiteEvaluator())
    frame = helium_pair()
    driver = evaluate(term)
    gc.collect()
    driver.run(frame)
    energy = term.last_qm_energy()
    assert np.isfinite(energy) and energy != 0
    assert term.last_n_links() == term.last_vdw_energy() == 0
    assert len(term.last_force_residual()) == 3
    np.testing.assert_array_equal(frame["atoms"]["qm"], [1, 0])
    del term
    gc.collect()
    driver.run(frame)
    assert frame.meta["energy"] == pytest.approx(energy)


@pytest.mark.parametrize(
    "changes, pattern",
    [
        ({"qm": None}, "qm|Qm"),
        ({"charge": None}, "charge"),
        ({"type_id": None}, "type_id"),
        ({"atomic_number": None}, "atomic_number"),
        ({"qm": np.zeros(2, np.uint64)}, "all-zero"),
        ({"qm": np.array([1, 2], np.uint64)}, "qm"),
        ({"qm": [1.0, 0.0]}, "dtype|qm"),
        ({"charge": [0.2, 0.5]}, "kAtom_charge"),
        ({"charge": [0.0, np.nan]}, "finite"),
        ({"x": [0.0, np.inf]}, "finite"),
        ({"x": [0.0, 0.0]}, "distances"),
    ],
)
def test_evaluate_validates_embedding_fields(changes, pattern):
    term = atv.scf.QmmmElectrostatic([], 5, 3)
    term.set_evaluator(atv.scf.NuclearSiteEvaluator())
    with pytest.raises((RuntimeError, ValueError), match=pattern):
        evaluate(term).run(helium_pair(**changes))


def test_evaluate_requires_engine():
    term = atv.scf.QmmmElectrostatic([], 5, 3)
    with pytest.raises(RuntimeError, match="set_evaluator"):
        evaluate(term).run(helium_pair())


def test_evaluate_drops_site_after_cutoff_crossing():
    term = atv.scf.QmmmElectrostatic([], 5, 2)
    term.set_evaluator(atv.scf.NuclearSiteEvaluator())
    frame = helium_pair()
    driver = evaluate(term)
    driver.run(frame)
    assert term.last_qm_energy() > 0
    frame["atoms"].insert("x", np.array([0.0, 2.01]))
    driver.run(frame)
    assert frame.meta["energy"] == term.last_qm_energy() == 0
    np.testing.assert_array_equal(frame["atoms"]["fx"], [0, 0])
