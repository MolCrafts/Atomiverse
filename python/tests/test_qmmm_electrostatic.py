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
    # PySCF 2.15.1, qmmm.add_mm_charges, neutral singlet RHF/6-31G, MINAO,
    # conv_tol=1e-11, conv_tol_grad=sqrt(1e-11). In the 10 Å cube the nearest
    # hosts are H, F, H. Shift H and sites 1 and 3 by -10 Å along x, then
    # multiply by 1.8897261245650618 for the molecular input in bohr.
    # kernel() in Eh, -grad.kernel() and -(grad_hcore_mm(dm)+grad_nuc_mm()) in Eh/bohr.
    wrapped = np.array([[0.38, 5, 5], [9.47, 5.11, 4.93], [8.82, 6.73, 5.36], [1.63, 3.44, 4.56], [5.12, 5.40, 5.41]])
    whole = wrapped.copy()
    whole[[1, 2, 4], 0] -= 10
    shifted = wrapped + 10 * np.array([[1, 0, -1], [0, -1, 0], [-1, 1, 0], [0, 0, 1], [1, -1, 0]])
    energy = -99.96348129554538
    forces = [
        [-0.002320034214992, 0.009250197556537, 0.003024197391120],
        [0.000836050272397, -0.012638237521150, -0.004176059288091],
        [0.000398329261019, 0.006134178625471, 0.001957781483701],
        [0.001449829532721, -0.002765354919456, -0.000873665253768],
        [-0.000364174851148, 0.000019216258595, 0.000067745667037],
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
        term.set_evaluator(atv.scf.RHF("6-31G", tol=1e-11, max_iter=100))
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


def test_evaluate_caps_minimum_image_bond_and_projects_site_force():
    # He at 0.5, deleted MM partner at -1.5, link H at -0.5, site at 2.5 Å.
    frame = helium_pair(
        x=[0.5, 8.5, 2.5],
        y=np.zeros(3),
        z=np.zeros(3),
        charge=[0.0, -0.5, 0.5],
        type_id=np.ones(3, np.uint64),
        atomic_number=np.array([2, 1, 1], np.uint64),
        qm=np.array([1, 0, 0], np.uint64),
    )
    frame.box = molpy.Box.cube(10.0)
    bonds = molpy.Block()
    for key, value in {"atomi": 0, "atomj": 1, "type_id": 1}.items():
        bonds.insert(key, np.array([value], np.uint64))
    frame["bonds"] = bonds
    term = atv.scf.QmmmElectrostatic([], 4, 4)
    term.set_link_scale(0.5)
    term.set_evaluator(atv.scf.NuclearSiteEvaluator())
    evaluate(term).run(frame)
    assert term.last_n_links() == 1
    # Coulomb law in metal units. Each endpoint receives half the cap force.
    kq = 27.211386245988 / 1.8897261245650618 * 0.5
    assert term.last_qm_energy() == pytest.approx(kq * (2 / 2 + 1 / 3), rel=1e-12)
    he, cap = -kq * 2 / 2**2, -kq / 3**2
    np.testing.assert_allclose(frame["atoms"]["fx"], [he + cap / 2, cap / 2, -he - cap], rtol=1e-12)
