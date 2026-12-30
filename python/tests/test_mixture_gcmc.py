"""Public μVT exchange of a neutral guest with fixed interacting hosts."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MC", "ATV_BUILD_POTENTIALS")

# Shifted 12-6 at rc=2.5 with Lorentz-Berthelot mixing. For d = r_i - r_j,
# q=(sigma/r)^6, U=4 epsilon (q²-q-qc²+qc), F_i=24 epsilon q (2q-1) d/r².
# Independent scalar values for both guests, then each survivor, keyed by tag.
_PINS = {
    (11, 23): (
        -0.5380265897552104,
        {
            11: [-1.215672466654522, 0.022204823982866218, 0],
            23: [0.018504019985721848, -0.6012192395059439, 0],
            91: [1.1971684466688002, 0.5790144155230776, 0],
        },
    ),
    (11,): (-0.37869060096, {11: [-1.1971684466688002, 0, 0], 91: [1.1971684466688002, 0, 0]}),
    (23,): (-0.1520098515712873, {23: [0, -0.5790144155230776, 0], 91: [0, 0.5790144155230776, 0]}),
}


def _frame(guests=2, *, tagged=True):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box(molpy.core.Cell.matrix((8 * np.eye(3)).tolist()))
    atoms = molpy.Block()
    if tagged:
        atoms.insert("tag", np.array([*[11, 23][:guests], 91], dtype=np.int32))
    atoms.insert("type_id", np.array([2] * guests + [1], dtype=np.uint32))
    atoms.insert("atomic_number", np.array([2] * guests + [18], dtype=np.uint32))
    atoms.insert("mass", np.array([1.0] * guests + [4.0]))
    xyz = [*[(4.25, 3.0, 3.0), (3.0, 4.5, 3.0)][:guests], (3.0, 3.0, 3.0)]
    for key, column in zip("xyz", np.array(xyz).T, strict=True):
        atoms.insert(key, column.copy())
    frame["atoms"] = atoms
    return frame


def _potential(epsilon=0.25):
    pair = atv.potentials.pair
    return pair.LJCut([pair.LJTypeCoeff(1, 1, 1, 1.1), pair.LJTypeCoeff(2, 2, epsilon, 0.9)], 2.5, energy_shift=True)


def _chain(mu, seed, epsilon=0.25, *, mixed_moves=False, temperature=1, units="lj"):
    chain = atv.montecarlo.GCMC(temperature, mu, 1, seed, units=units)
    chain.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    chain.set_evaluator(_potential(epsilon))
    mover = atv.montecarlo.InsertDeleteMove(2, 2, 1, allow_hosts=True)
    if mixed_moves:
        mover = atv.montecarlo.MoveSelector().add(atv.montecarlo.TranslateMove(0.1), 1).add(mover, 1)
    chain.set_mover(mover)
    return chain


@pytest.mark.parametrize(
    "seed,mu,verb,guests",
    [
        (2, -1000, "delete", (11,)),
        (3, -1000, "delete", (23,)),
        (2, 1000, "delete", (11, 23)),
        (1, -1000, "insert", (11, 23)),
    ],
)
def test_run_scores_all_pairs_and_exports_accepted_state(seed, mu, verb, guests):
    frame = _frame()
    chain = _chain(mu, seed)
    assert chain.run(frame, 0) == 0
    assert chain.current_energy() == pytest.approx(_PINS[11, 23][0], rel=1e-8)
    assert chain.run(frame, 1) == 1
    assert chain.attempts() == chain.attempts(verb) == 1
    assert chain.accepts() == chain.accepts(verb) == 2 - len(guests)
    energy, forces = _PINS[guests]
    assert chain.n_atoms() == len(forces)
    assert chain.current_energy() == frame.meta["energy"] == pytest.approx(energy, rel=1e-8)
    atoms = frame["atoms"]
    assert sorted(atoms["tag"]) == sorted(forces)
    for axis in "xyz":
        np.testing.assert_array_equal(atoms["f" + axis], 0)
    host = list(atoms["tag"]).index(91)
    assert [atoms[k][host] for k in ("type_id", "atomic_number", "mass", "x", "y", "z")] == [1, 18, 4, 3, 3, 3]

    evaluator = atv.Evaluate(units="lj")
    evaluator.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    evaluator.set_evaluator(_potential()).run(frame)
    assert frame.meta["energy"] == pytest.approx(energy, rel=1e-8)
    atoms = frame["atoms"]
    for row, tag in enumerate(atoms["tag"]):
        for axis, expected in zip("xyz", forces[tag], strict=True):
            assert atoms["f" + axis][row] == pytest.approx(expected, rel=1e-8, abs=1e-10 if expected == 0 else 0)


@pytest.mark.parametrize("mu,accepted", [(-1000, 1), (1000, 0)])
def test_run_clears_evaluated_forces_after_delete_trial(mu, accepted):
    frame = _frame(1)
    evaluator = atv.Evaluate(units="lj")
    evaluator.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    evaluator.set_evaluator(_potential()).run(frame)
    _, forces = _PINS[(11,)]
    assert frame["atoms"]["fx"][1] == pytest.approx(forces[91][0], rel=1e-8)

    chain = _chain(mu, 7)
    assert chain.run(frame, 1) == chain.attempts("delete") == 1
    assert chain.accepts("delete") == accepted
    atoms = frame["atoms"]
    assert list(atoms["tag"]) == ([91] if accepted else [11, 91])
    for axis in "xyz":
        np.testing.assert_array_equal(atoms["f" + axis], 0)


def test_run_delete_exports_original_row_tag_and_default_images():
    frame = _frame(1, tagged=False)
    chain = _chain(-1000, 7)
    assert chain.run(frame, 1) == chain.accepts("delete") == 1
    atoms = frame["atoms"]
    assert list(atoms["type_id"]) == [1]
    assert list(atoms["tag"]) == [1]  # The host moved from row 1 to row 0.
    for axis in "xyz":
        np.testing.assert_array_equal(atoms["i" + axis], [0])


def test_allow_hosts_is_read_only():
    move = atv.montecarlo.InsertDeleteMove
    assert move(2, 2, 1).allow_hosts is False
    mixture = move(2, 2, 1, allow_hosts=True)
    assert mixture.allow_hosts is True
    with pytest.raises(AttributeError):
        mixture.allow_hosts = False


@pytest.mark.parametrize("key", ["group_mask", "pw_species", "formal_charge"])
@pytest.mark.parametrize("mixed_moves,resume", [(False, False), (True, False), (False, True)])
def test_run_rejects_annotations_before_exchange(key, mixed_moves, resume):
    frame = _frame(1)
    chain = _chain(-8.995140224653525, 7, epsilon=0, mixed_moves=mixed_moves)
    if resume:
        chain.run(frame, 0)
    atoms = frame["atoms"].copy()
    atoms.insert(key, np.array([1, 2], dtype=np.int64 if key == "formal_charge" else np.uint64))
    frame["atoms"] = atoms
    with pytest.raises(ValueError, match=key):
        chain.run(frame, 2)
    assert chain.attempts() == 0
    assert list(frame["atoms"]["tag"]) == [11, 91]
    np.testing.assert_array_equal(frame["atoms"][key], [1, 2])


def test_run_counts_empty_delete_only_in_aggregate():
    frame = _frame(0)
    chain = _chain(1000, 7)
    assert chain.run(frame, 1) == chain.attempts() == 1
    assert chain.attempts("delete") == chain.attempts("insert") == chain.accepts() == 0
    assert chain.n_atoms() == 1
    assert list(frame["atoms"]["tag"]) == [91]


@pytest.mark.parametrize("guest_tag", [11, 92])
def test_run_replaces_guest_and_moves_host_at_unchanged_length(guest_tag):
    # Frenkel & Smit (2002) §5.6.1, zV=1. Both 1 -> 0 and 0 -> 1 have unit acceptance.
    frame = _frame(1)
    atoms = frame["atoms"].copy()
    atoms["tag"][0] = guest_tag
    atoms.insert("vx", np.array([1.0, 2.0]))
    atoms.insert("charge", np.array([0.0, -0.5]))
    atoms.insert("ix", np.array([0, 3], dtype=np.int32))
    frame["atoms"] = atoms
    chain = _chain(-8.995140224653525, 7, epsilon=0)
    assert chain.run(frame, 2) == chain.attempts() == chain.accepts() == 2
    assert chain.accepts("delete") == chain.accepts("insert") == 1
    assert chain.n_atoms() == 2
    assert chain.current_energy() == frame.meta["energy"] == 0
    atoms = frame["atoms"]
    assert atoms["tag"][0] == 91
    assert atoms["tag"][1] == max(guest_tag, 91) + 1
    assert list(atoms["type_id"]) == [1, 2]
    assert list(atoms["atomic_number"]) == [18, 2]
    assert list(atoms["mass"]) == [4, 1]
    assert [atoms[k][0] for k in "xyz"] == [3, 3, 3]
    np.testing.assert_array_equal(atoms["vx"], [2, 0])
    np.testing.assert_array_equal(atoms["charge"], [-0.5, 0])
    np.testing.assert_array_equal(atoms["ix"], [3, 0])


@pytest.mark.parametrize("style", ["si", "lj"])
def test_run_replaces_guest_in_destination_units(style):
    # One run mass unit is 1 g/mol. The reduced reference uses twice that mass.
    amu = 1e-3 / 6.02214076e23
    mass = amu if style == "si" else 0.5
    length = 1e-10 if style == "si" else 1.0
    frame = _frame(1)
    reference = atv.units.ReducedReference("guest pair", 2 * amu, 1e-10, 1e-21) if style == "lj" else None
    atv.units.annotate(frame, style, reference=reference)
    frame.box = molpy.Box.cube(8 * length)
    atoms = frame["atoms"].copy()
    atoms["mass"][:] = np.array([mass, 4 * mass])
    for axis in "xyz":
        atoms[axis][:] = np.asarray(atoms[axis]) * length
    frame["atoms"] = atoms

    # μ = kT ln(Λ³/V) in eV for T=300 K, m=1 amu, V=(8 Å)³. Both proposals accept.
    chain = _chain(-0.16065898310293644, 7, epsilon=0, temperature=300, units="metal")
    assert chain.run(frame, 2) == 2
    assert chain.accepts("delete") == chain.accepts("insert") == 1
    assert frame.meta["units_style"] == style
    if reference is not None:
        assert frame.meta["units_lj_identity"] == reference.identity
        assert frame.meta["units_lj_mass_kg"] == reference.mass_kg
    atoms = frame["atoms"]
    assert list(atoms["tag"]) == [91, 92]
    np.testing.assert_allclose(atoms["mass"], [4 * mass, mass], rtol=1e-12, atol=0)
    assert atoms["x"][0] == pytest.approx(3 * length, rel=1e-12, abs=0)
