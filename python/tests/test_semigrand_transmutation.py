"""Binary semigrand MC on a periodic pair and an isolated spectator."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MC", "ATV_BUILD_POTENTIALS")


def test_transmutation_type_ids_are_ordered_and_read_only():
    move = atv.montecarlo.TransmutationMove(type_a=4, type_b=1)
    assert (move.type_a, move.type_b) == (4, 1)
    with pytest.raises(AttributeError):
        move.type_a = 2
    with pytest.raises(AttributeError):
        move.type_b = 3


@pytest.fixture
def periodic_pair():
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(8.0)
    atoms = molpy.Block()
    for key, values in zip("xyz", ([0.25, 7.5, 4.0], [3.0, 2.0, 6.0], [3.0, 2.5, 6.0]), strict=True):
        atoms.insert(key, np.array(values))
        atoms.insert("v" + key, np.array([0.25, -0.5, 0.125]))
        atoms.insert("i" + key, np.array([1, -1, 0], dtype=np.int32))
    atoms.insert("mass", np.ones(3))
    atoms.insert("charge", np.zeros(3))
    atoms.insert("tag", np.array([11, 42, 13], dtype=np.int32))
    atoms.insert("atomic_number", np.array([8, 9, 10], dtype=np.uint32))
    atoms.insert("type_id", np.array([0, 2, 2], dtype=np.uint64))
    frame["atoms"] = atoms
    return frame


@pytest.fixture
def pair():
    coeff = atv.potentials.pair.LJTypeCoeff
    return atv.potentials.pair.LJCut([coeff(0, 2, 1.0, 1.0), coeff(1, 2, 0.5, 1.0)], 2.5, energy_shift=True)


@pytest.mark.parametrize("initial", [0, 1])
@pytest.mark.parametrize("mu", [-1000.0, 1000.0])
def test_run_resolves_label_energy_forces_and_counts(periodic_pair, pair, initial, mu):
    # Closed form at T*=1. With site minus C = (0.75, 1, 0.5) after wrapping,
    # q = r^-6, qc = 2.5^-6, U = 4 epsilon (q²-q-qc²+qc),
    # F = 24 epsilon (2q²-q) r_vec/r². The isolated C sees no neighbour.
    energy = (-0.5426398616709398, -0.2713199308354699)
    forces = np.array(
        [
            [-1.107646125325037, -1.4768615004333823, -0.7384307502166911],
            [-0.5538230626625185, -0.7384307502166911, -0.36921537510834557],
        ]
    )
    frame = periodic_pair
    atoms = frame["atoms"]
    atoms.insert("type_id", np.array([initial, 2, 2], dtype=np.uint64))
    original = {key: np.array(atoms[key]) for key in sorted(atoms.keys())}
    frame["atoms"] = atoms
    mc = atv.montecarlo.MC(seed=7, units="lj")
    mc.set_semigrand(temperature=1.0, delta_mu=mu)
    mc.set_mover(atv.montecarlo.TransmutationMove(0, 1))
    mc.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    mc.set_evaluator(pair)
    target = int(mu > 0)
    for step, budget in enumerate((0, 1, 1)):
        assert mc.run(frame, budget) == budget
        final = target if step else initial
        assert mc.attempts() == step
        assert mc.accepts() == int(initial != final)
        assert mc.n_atoms() == 3
        for label, verb in enumerate(("a_to_b", "b_to_a")):
            attempts = (initial, target)[:step].count(label)
            accepted = int(initial == label and initial != final)
            assert mc.attempts(verb) == attempts
            assert mc.accepts(verb) == accepted
            assert mc.acceptance_ratio(verb) == (accepted / attempts if attempts else 0.0)
        atoms = frame["atoms"]
        assert atoms["type_id"].dtype == original["type_id"].dtype
        np.testing.assert_array_equal(atoms["type_id"], [final, 2, 2])
        for key, values in original.items():
            if key != "type_id":
                np.testing.assert_array_equal(atoms[key], values)
        assert mc.current_energy() == frame.meta["energy"]
        assert mc.current_energy() == pytest.approx(energy[final], rel=1e-8, abs=0)
        actual = np.column_stack([atoms["f" + axis] for axis in "xyz"])
        np.testing.assert_allclose(actual[:2], [forces[final], -forces[final]], rtol=1e-8, atol=0)
        np.testing.assert_allclose(actual[2], 0, rtol=0, atol=1e-10)
    with pytest.raises(RuntimeError, match="already run"):
        mc.set_semigrand(1.0, 0.0)


@pytest.mark.parametrize(
    "problem, message",
    [
        ("nvt", "set_semigrand"),
        ("translate", "TransmutationMove"),
        ("list", "NeighborList"),
        ("table", "outside the coefficient table"),
        ("mass", "equal positive finite masses"),
        ("tail", "tail correction"),
        ("evaluator", "LJCut"),
    ],
)
def test_run_refuses_incompatible_configuration(periodic_pair, pair, problem, message):
    mc = atv.montecarlo.MC(seed=7, units="lj")
    if problem == "nvt":
        mc.set_nvt(1.0)
    else:
        mc.set_semigrand(1.0, 0.0)
    if problem == "translate":
        mc.set_mover(atv.montecarlo.TranslateMove(0.1))
    else:
        mc.set_mover(atv.montecarlo.TransmutationMove(0, 3 if problem == "table" else 1))
    if problem != "list":
        mc.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    if problem == "mass":
        atoms = periodic_pair["atoms"]
        atoms.insert("type_id", np.array([0, 1, 2], dtype=np.uint64))
        atoms.insert("mass", np.array([1.0, 2.0, 1.0]))
        periodic_pair["atoms"] = atoms
    if problem == "tail":
        pair.set_tail_correction(True)
    mc.set_evaluator(atv.potentials.bond.Harmonic([1.0], [1.0]) if problem == "evaluator" else pair)
    with pytest.raises((ValueError, RuntimeError), match=message):
        mc.run(periodic_pair, 1)


def test_move_selector_refuses_transmutation():
    with pytest.raises(ValueError, match="direct"):
        atv.montecarlo.MoveSelector().add(atv.montecarlo.TransmutationMove(0, 1), 1.0)
