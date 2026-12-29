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


def test_evaluate_embeds_each_charge_beside_its_closest_reconstructed_atom():
    # PySCF 2.15.1, qmmm.add_mm_charges, neutral singlet RHF/STO-3G, MINAO,
    # conv_tol=1e-11, conv_tol_grad=sqrt(1e-11). In the 10 Å cube the nearest
    # hosts are H, F, H. Shift H and sites 1 and 3 by -10 Å along x, then
    # multiply by 1.8897261245650618 for the molecular input in bohr.
    # kernel() in Eh, -grad.kernel() and -(grad_hcore_mm(dm)+grad_nuc_mm()) in Eh/bohr.
    wrapped = np.array([[0.38, 5, 5], [9.47, 5.11, 4.93], [8.82, 6.73, 5.36], [1.63, 3.44, 4.56], [5.12, 5.40, 5.41]])
    whole = wrapped.copy()
    whole[[1, 2, 4], 0] -= 10
    shifted = wrapped + 10 * np.array([[1, 0, -1], [0, -1, 0], [-1, 1, 0], [0, 0, 1], [1, -1, 0]])
    energy = -98.5599704391445
    forces = [
        [0.060621713945101, -0.002789160497430, 0.006278881043616],
        [-0.061436438858046, 0.000767121203562, -0.006965122865403],
        [0.000142550785622, 0.003457867801250, 0.001093103602364],
        [0.000868692023627, -0.001444741343165, -0.000443017022067],
        [-0.000196517896313, 0.000008912835786, 0.000036155241492],
    ]
    for xyz in (wrapped, whole, shifted):
        frame = molpy.Frame()
        frame.meta["units_style"] = "metal"
        frame.box = molpy.Box.cube(10.0)
        atoms = molpy.Block()
        for axis, column in zip("xyz", xyz.T, strict=True):
            atoms.insert(axis, column.copy())
        atoms.insert("atomic_number", np.array([9, 1, 8, 8, 8], np.uint64))
        atoms.insert("type_id", np.ones(5, np.uint64))
        atoms.insert("qm", np.array([1, 1, 0, 0, 0], np.uint64))
        atoms.insert("charge", np.array([0.0, 0.0, 0.31, -0.23, 0.17]))
        frame["atoms"] = atoms
        term = atv.scf.QmmmElectrostatic([], 4.95, 4.95)
        term.set_evaluator(atv.scf.RHF("STO-3G", tol=1e-11, max_iter=100))
        driver = atv.Evaluate(units="metal").set_evaluator(term)
        driver.set_neighbor(atv.neighbor.NeighborList(4.95, 0.3)).run(frame)
        assert term.last_n_links() == term.last_vdw_energy() == 0
        e = frame.meta["energy"] / 27.211386245988
        f = np.column_stack([frame["atoms"][axis] for axis in ("fx", "fy", "fz")])
        f /= 27.211386245988 * 1.8897261245650618
        np.testing.assert_allclose(e, energy, atol=1e-8, rtol=0)
        np.testing.assert_allclose(f, forces, atol=1e-6, rtol=0)
        np.testing.assert_allclose(f.sum(axis=0), 0, atol=1e-10, rtol=0)
        if xyz is wrapped:
            first_energy, first_forces = e, f
        else:
            np.testing.assert_allclose(e, first_energy, atol=1e-8, rtol=0)
            np.testing.assert_allclose(f, first_forces, atol=1e-6, rtol=0)
