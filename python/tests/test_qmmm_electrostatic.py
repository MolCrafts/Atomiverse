"""Ownership and Frame contract of the electrostatic Evaluate component."""

import gc

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless
from atomiverse._binding import _cpp

skip_module_unless("ATV_BUILD_HF", "ATV_BUILD_POTENTIALS")
pytestmark = pytest.mark.skipif(not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")


def embedding_frame(**changes):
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
    frame = embedding_frame()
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


# PySCF 2.15.1, H2O+ doublet/6-31G and qmmm.add_mm_charges (Bohr, e)
# at the two geometries below. MINAO, conv_tol=1e-11, conv_tol_grad=1e-8.
# PBE level 3, alignment=1, no sorting or density pruning, grid_response=True.
# Each pair is kernel() [Eh] and forces [Eh/bohr] in Frame order:
# -grad.kernel(), then -(grad_hcore_mm(P_alpha + P_beta) + grad_nuc_mm()).
_OPEN_SHELL = {
    "UHF": [
        (
            -75.56155253500411,
            [
                [0.0094817100152, -0.0086283703712, 0.0063205839018],
                [0.0394637275905, 0.0057065197596, -0.0065373791080],
                [-0.0634008983859, 0.0031166473599, -0.0122091324229],
                [0.0086439450077, -0.0085486493035, 0.0075070758719],
                [0.0058115157725, 0.0083538525552, 0.0049188517571],
            ],
        ),
        (
            -75.56552225231337,
            [
                [0.0092723918789, -0.0085251706912, 0.0059567911228],
                [0.0400496068773, 0.0046759124838, -0.0056884278782],
                [-0.0629442029858, 0.0029533687784, -0.0118805514803],
                [0.0078231987665, -0.0074418059440, 0.0067012413038],
                [0.0057990054630, 0.0083376953730, 0.0049109469319],
            ],
        ),
    ],
    "UKS": [
        (
            -75.82356576747098,
            [
                [0.0051169500163, -0.0587792748715, 0.0058030074001],
                [0.0611852113644, 0.0306891363226, -0.0049439838203],
                [-0.0811945036210, 0.0281225114740, -0.0136034237798],
                [0.0088632290386, -0.0083611027262, 0.0076184330220],
                [0.0060291132015, 0.0083287298012, 0.0051259671781],
            ],
        ),
        (
            -75.82757243460784,
            [
                [0.0051150634438, -0.0587614763309, 0.0055318151304],
                [0.0617062182725, 0.0296888379106, -0.0041349261675],
                [-0.0808431736273, 0.0280480631943, -0.0133079704250],
                [0.0080043659845, -0.0072873931550, 0.0067933137803],
                [0.0060175259266, 0.0083119683809, 0.0051177676818],
            ],
        ),
    ],
}


@pytest.mark.parametrize("method", ["UHF", "UKS"])
@pytest.mark.parametrize("wrapped", [False, True])
def test_evaluate_open_shell_site_displacement(method, wrapped):
    if method == "UHF":
        engine = atv.scf.UHF("6-31G", 5, 4, charge=1, tol=1e-11)
    else:
        engine = atv.scf.UKS("6-31G", 5, 4, xc="PBE", charge=1, tol=1e-11)
        engine.set_grid("Fine")
    engine.set_init_guess("minao")
    engine.set_convergence(1e-11, 1e-8)
    term = atv.scf.QmmmElectrostatic([], lj_cutoff=5, embed_cutoff=5)
    term.set_evaluator(engine)
    del engine
    gc.collect()
    driver = evaluate(term)
    bohr_per_angstrom = 1.8897261245650618
    hartree = 27.211386245988
    force_unit = hartree * bohr_per_angstrom
    for site, (energy, forces) in zip([[3.7, -1.4, 2.6], [3.91, -1.53, 2.77]], _OPEN_SHELL[method], strict=True):
        xyz = np.array([[0, 0, 0], [1.43, 1.10, 0.08], [-1.36, 1.16, -0.12], site, [-3.2, -2.1, -2.4]])
        coordinates = xyz / bohr_per_angstrom
        if wrapped:
            coordinates %= 12.0
        x, y, z = coordinates.T
        frame = embedding_frame(
            x=x,
            y=y,
            z=z,
            charge=[0.0, 0.0, 0.0, 0.37, -0.29],
            type_id=np.ones(5, np.uint64),
            atomic_number=np.array([8, 1, 1, 1, 1], np.uint64),
            qm=np.array([1, 1, 1, 0, 0], np.uint64),
        )
        if wrapped:
            frame.box = molpy.Box.cube(12.0)
        driver.run(frame)
        assert frame.meta["energy"] / hartree == pytest.approx(energy, abs=1e-8, rel=0)
        assert term.last_qm_energy() / hartree == pytest.approx(energy, abs=1e-8, rel=0)
        assert term.last_n_links() == term.last_vdw_energy() == 0
        actual = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")]) / force_unit
        np.testing.assert_allclose(actual, forces, atol=1e-6, rtol=0)
        np.testing.assert_allclose(actual.sum(axis=0), 0, atol=1e-6, rtol=0)
        np.testing.assert_allclose(np.asarray(term.last_force_residual()) / force_unit, 0, atol=1e-6, rtol=0)


def test_evaluate_rejects_inconsistent_spin_counts():
    term = atv.scf.QmmmElectrostatic([], 5, 3)
    term.set_evaluator(atv.scf.UHF("STO-3G", 1, 0))
    with pytest.raises(ValueError, match="inconsistent occupation"):
        evaluate(term).run(embedding_frame())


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
        evaluate(term).run(embedding_frame(**changes))


def test_evaluate_requires_engine():
    term = atv.scf.QmmmElectrostatic([], 5, 3)
    with pytest.raises(RuntimeError, match="set_evaluator"):
        evaluate(term).run(embedding_frame())


def test_evaluate_drops_site_after_cutoff_crossing():
    term = atv.scf.QmmmElectrostatic([], 5, 2)
    term.set_evaluator(atv.scf.NuclearSiteEvaluator())
    frame = embedding_frame()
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
    frame = embedding_frame(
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
