"""Ownership and Frame contract of the electrostatic coupling in Evaluate and Minimize."""

import gc

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_HF", "ATV_BUILD_POTENTIALS")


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


def embedding_driver(term, minimize=False, cutoff=5.0):
    if minimize:
        driver = atv.minimizer.Minimize(units="metal").set_evaluator(term)
        driver.set_optimizer(atv.minimizer.LBFGS())
    else:
        driver = atv.Evaluate(units="metal").set_evaluator(term)
    return driver.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.3))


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
    driver = embedding_driver(term)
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
@pytest.mark.parametrize("minimize", [False, pytest.param(True, marks=needs("ATV_BUILD_MINIMIZER"))])
def test_driver_open_shell_site_displacement(method, wrapped, minimize):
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
    driver = embedding_driver(term, minimize)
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
        args = (frame, 0) if minimize else (frame,)
        driver.run(*args)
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
        embedding_driver(term).run(embedding_frame())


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
@pytest.mark.parametrize("minimize", [False, pytest.param(True, marks=needs("ATV_BUILD_MINIMIZER"))])
def test_driver_validates_embedding_fields(changes, pattern, minimize):
    term = atv.scf.QmmmElectrostatic([], 5, 3)
    term.set_evaluator(atv.scf.NuclearSiteEvaluator())
    frame = embedding_frame(**changes)
    driver = embedding_driver(term, minimize)
    args = (frame, 0) if minimize else (frame,)
    with pytest.raises((RuntimeError, ValueError), match=pattern):
        driver.run(*args)


def test_evaluate_requires_engine():
    term = atv.scf.QmmmElectrostatic([], 5, 3)
    with pytest.raises(RuntimeError, match="set_evaluator"):
        embedding_driver(term).run(embedding_frame())


def test_evaluate_drops_site_after_cutoff_crossing():
    term = atv.scf.QmmmElectrostatic([], 5, 2)
    term.set_evaluator(atv.scf.NuclearSiteEvaluator())
    frame = embedding_frame()
    driver = embedding_driver(term)
    driver.run(frame)
    assert term.last_qm_energy() > 0
    frame["atoms"].insert("x", np.array([0.0, 2.01]))
    driver.run(frame)
    assert frame.meta["energy"] == term.last_qm_energy() == 0
    np.testing.assert_array_equal(frame["atoms"]["fx"], [0, 0])


def embedded_frame(xyz, species, nqm, charges, bonds=()):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    for k, col in zip("xyz", np.array(xyz, float).T, strict=True):
        atoms.insert(k, col.copy())
    atoms.insert("atomic_number", np.array(species, np.uint64))
    atoms.insert("type_id", np.ones(len(species), np.uint64))
    atoms.insert("charge", np.array(charges, float))
    atoms.insert("qm", (np.arange(len(species)) < nqm).astype(np.uint64))
    frame["atoms"] = atoms
    if bonds:
        block = molpy.Block()
        for k, col in zip(("atomi", "atomj", "type_id"), np.array(bonds, np.uint64).T, strict=True):
            block.insert(k, col.copy())
        frame["bonds"] = block
    return frame


def embedded_minimize(max_ls=20):
    rhf = atv.scf.RHF("STO-3G", tol=1e-11)
    rhf.set_convergence(1e-11, residual=1e-9)
    term = atv.scf.QmmmElectrostatic([], 6, 6)
    term.set_evaluator(rhf)
    term.set_link_scale(0.5)
    opt = atv.minimizer.Minimize(units="metal")
    opt.set_evaluator(term)
    opt.set_optimizer(atv.minimizer.LBFGS(memory=5, max_ls=max_ls))
    opt.add_criterion(atv.minimizer.ForceConverged(2e-5, 1.2e-5, 1e-4, 1e-4, 1e-7))
    opt.set_neighbor(atv.neighbor.NeighborList(6, 0.3))
    return opt


def linked_frame(x=1.45):
    frame = embedded_frame([[0, 0, 0], [x, 0, 0], [4.45, 0, 0]], [1, 1, 1], 1, [0, -0.2, 0.25], [(0, 1, 0), (1, 2, 1)])
    frame["atoms"].insert("fixed", np.array([1, 0, 1], np.int32))
    return frame


# PySCF 2.15.1 RHF/STO-3G with add_mm_charges (+0.25 e at 4.45 Å),
# conv_tol=1e-11, conv_tol_grad=1e-9. Cold SCF energy and analytic QM
# and site gradients, including the cap Jacobian. OpenMM 8.6.1.dev-b399af4
# Reference adds the 1–2 harmonic bond (r0=0.299 nm, k=2000*96.48533212331002
# kJ/mol/nm²). Rows are the origin, five rejected and three accepted trials
# of a projected strong-Wolfe search. Units are Å, Eh and Eh/bohr.
LINK_TRIALS = [
    (1.45, -1.1171674267754308, [-0.006695831822621734, 0.0028573175965295873, 0.003838514226092211]),
    (1.3030708217546825, -1.1040666040111962, [0.03965531258567312, -0.10064989917918399, 0.06099458659351084]),
    (1.376535410877341, -1.114202767580056, [0.013912977132312931, -0.04632959936137109, 0.03241662222905829]),
    (1.4132677054386706, -1.1165382916633626, [0.003036838502694039, -0.021164423001102932, 0.01812758449840844]),
    (1.4316338527193353, -1.1170612679156857, [-0.001964539387415476, -0.00901851382393097, 0.010983053211346419]),
    (1.4408169263596675, -1.1171658678090406, [-0.004363007589749612, -0.0030477770634123177, 0.007410784653161946]),
    (1.4454084631798338, -1.1171794564635078, [-0.005537510692540881, -0.00008713897718626035, 0.005624649669727468]),
    (1.4455443462578164, -1.1171794676213693, [-0.005572021578551689, 2.3123699714397428e-7, 0.005571790341554885]),
    (1.4455439866250146, -1.1171794676214475, [-0.005571930259560098, 1.8698971190889146e-11, 0.005571930240861342]),
]


def check_gradient(frame, energy, gradient):
    hartree = 27.211386245988
    forces = np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])
    assert frame.meta["energy"] / hartree == pytest.approx(energy, abs=1e-8, rel=0)
    np.testing.assert_allclose(-forces / (hartree * 1.8897261245650618), gradient, atol=1e-6, rtol=0)


@needs("ATV_BUILD_MINIMIZER")
@pytest.mark.parametrize("x,energy,gx", LINK_TRIALS)
def test_minimize_link_trial(x, energy, gx):
    opt = embedded_minimize()
    opt.set_evaluator(atv.potentials.bond.Harmonic([0, 10], [1.45, 2.99]))
    frame = linked_frame(x)
    opt.run(frame, 0)
    check_gradient(frame, energy, np.column_stack([gx, np.zeros((3, 2))]))


@needs("ATV_BUILD_MINIMIZER")
def test_minimize_retains_embedding_and_refreshes_geometry():
    opt = embedded_minimize()
    opt.set_evaluator(atv.potentials.bond.Harmonic([0, 10], [1.45, 2.99]))
    gc.collect()
    frame = linked_frame()
    opt.run(frame, 0)
    frame["atoms"]["y"][1] = 0.08
    opt.run(frame, 0)
    # Same reference as LINK_TRIALS with the mobile partner displaced in y.
    check_gradient(
        frame,
        -1.1171307790446803,
        [
            [-0.007235694862996578, -0.0003942267550306553, 0],
            [0.0029837114051673, 0.0005052040491576922, 0],
            [0.004251983457829639, -0.00011097729412702472, 0],
        ],
    )
    np.testing.assert_array_equal(frame["atoms"]["qm"], [1, 0, 0])
    np.testing.assert_array_equal(frame["atoms"]["fixed"], [1, 0, 1])


@needs("ATV_BUILD_MINIMIZER")
@pytest.mark.parametrize("budget, index, reason", [(1, 0, "lbfgs_line_search_failed"), (20, -1, "force_converged")])
def test_minimize_publishes_only_accepted_geometry(budget, index, reason):
    frame = linked_frame()
    opt = embedded_minimize(budget)
    opt.set_evaluator(atv.potentials.bond.Harmonic([0, 10], [1.45, 2.99]))
    result = opt.run(frame, 100)
    assert result.stop_reason == reason
    assert result.converged == (reason == "force_converged")
    x, energy, gx = LINK_TRIALS[index]
    np.testing.assert_array_equal(frame["atoms"]["x"][[0, 2]], [0, 4.45])
    np.testing.assert_array_equal(frame["atoms"]["y"], np.zeros(3))
    np.testing.assert_array_equal(frame["atoms"]["z"], np.zeros(3))
    assert frame["atoms"]["x"][1] == pytest.approx(x, abs=1e-5 if result.converged else 0, rel=0)
    check_gradient(frame, energy, np.column_stack([gx, np.zeros((3, 2))]))


@needs("ATV_BUILD_MINIMIZER")
def test_minimize_embedded_water_without_links():
    # PySCF 2.15.1, same SCF settings as LINK_TRIALS, no MM energy.
    # add_mm_charges at the final two coordinates, grad_hcore_mm + grad_nuc_mm.
    frame = embedded_frame(
        [[0, 0, 0.1173], [0, 0.7572, -0.4692], [0, -0.7572, -0.4692], [0, 0, 3], [0, 0, -3]],
        [8, 1, 1, 1, 1],
        3,
        [0, 0, 0, 0.5, -0.5],
    )
    embedded_minimize().run(frame, 0)
    check_gradient(
        frame,
        -74.98418931920537,
        [
            [0, 0, -0.063053441335442],
            [0, -0.01788292880212561, 0.031195488002042637],
            [0, 0.017882928802126052, 0.031195488002043303],
            [0, 0, 0.004053776960875083],
            [0, 0, -0.003391311629519639],
        ],
    )


@needs("ATV_BUILD_MINIMIZER")
@pytest.mark.parametrize("cutoff", [None, 4.0])
def test_minimize_requires_covering_list(cutoff):
    term = atv.scf.QmmmElectrostatic([], 3, 5)
    term.set_evaluator(atv.scf.NuclearSiteEvaluator())
    driver = atv.minimizer.Minimize(units="metal").set_evaluator(term)
    driver.set_optimizer(atv.minimizer.LBFGS())
    if cutoff:
        driver.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.3))
    with pytest.raises(RuntimeError, match=r"neighbor|cutoff|Neighbor"):
        driver.run(embedding_frame(), 0)


@needs("ATV_BUILD_MINIMIZER")
def test_minimize_requires_engine():
    term = atv.scf.QmmmElectrostatic([], 5, 3)
    driver = atv.minimizer.Minimize(units="metal").set_evaluator(term)
    driver.set_optimizer(atv.minimizer.LBFGS())
    driver.set_neighbor(atv.neighbor.NeighborList(5, 0.3))
    with pytest.raises(RuntimeError, match="set_evaluator"):
        driver.run(embedding_frame(), 0)


@needs("ATV_BUILD_MINIMIZER")
@pytest.mark.parametrize(
    "optimizer,criterion", [("IsotropicCellRelax", None), ("LBFGS", "PressureConverged"), ("LBFGS", "StressConverged")]
)
def test_minimize_refuses_virial_consumers(optimizer, criterion):
    frame = embedding_frame()
    frame.box = molpy.Box.cube(12.0)
    term = atv.scf.QmmmElectrostatic([], 5, 3)
    term.set_evaluator(atv.scf.NuclearSiteEvaluator())
    driver = atv.minimizer.Minimize(units="metal").set_evaluator(term)
    driver.set_optimizer(getattr(atv.minimizer, optimizer)())
    driver.set_neighbor(atv.neighbor.NeighborList(5, 0.3))
    if criterion:
        driver.add_criterion(getattr(atv.minimizer, criterion)())
    with pytest.raises(RuntimeError, match=r"QmmmElectrostatic.*virial"):
        driver.run(frame, 0)
    assert term.last_qm_energy() == 0


@pytest.mark.parametrize("minimize", [False, pytest.param(True, marks=needs("ATV_BUILD_MINIMIZER"))])
def test_driver_embeds_each_charge_beside_its_closest_reconstructed_atom(minimize):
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
        frame = embedded_frame(xyz, [9, 1, 8, 8, 8], 2, [0.0, 0.0, 0.31, -0.23, 0.17])
        frame.box = molpy.Box.cube(10.0)
        term = atv.scf.QmmmElectrostatic([], 4.95, 4.95)
        term.set_evaluator(atv.scf.RHF("6-31G", tol=1e-11, max_iter=100))
        driver = embedding_driver(term, minimize, cutoff=4.95)
        args = (frame, 0) if minimize else (frame,)
        driver.run(*args)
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
    embedding_driver(term).run(frame)
    assert term.last_n_links() == 1
    # Coulomb law in metal units. Each endpoint receives half the cap force.
    kq = 27.211386245988 / 1.8897261245650618 * 0.5
    assert term.last_qm_energy() == pytest.approx(kq * (2 / 2 + 1 / 3), rel=1e-12)
    he, cap = -kq * 2 / 2**2, -kq / 3**2
    np.testing.assert_allclose(frame["atoms"]["fx"], [he + cap / 2, cap / 2, -he - cap], rtol=1e-12)
