"""Replay REST2 on borrowed, independently ordered Frames."""

import random

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD", "ATV_BUILD_PATH")

import atomiverse as atv


def replica(r, mask=(1, 0)):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    n = len(mask)
    atoms.insert("tag", np.array([7, 2, 3, 4][:n], np.int32))
    atoms.insert("solute", np.array(mask, np.uint64))
    atoms.insert("x", np.array([0.0, r, 10.0, 10.02][:n]))
    for key in "yz":
        atoms.insert(key, np.zeros(n))
    for key in ("mass", "charge"):
        atoms.insert(key, np.ones(n))
    frame["atoms"] = atoms
    return frame


def test_evaluate_writes_tempered_forces():
    h = atv.path.Rest2(300, 0, 1, 5, 1, 0, 0)
    f = replica(2.0)
    assert h.evaluate(f, 0.25) == 0.25
    assert f.meta["energy"] == 0.25
    assert f.meta["stress"][0] == 0.25
    np.testing.assert_array_equal(f["atoms"]["fx"], [-0.125, 0.125])


def test_attempt_records_trials_and_refreshes_slots():
    h = atv.path.Rest2(300, 0, 1, 5, 1, 0, 0)
    x, y = replica(2.0), replica(1.0)
    rejected = h.attempt(x, y, 1, 0.25, 0.9)
    assert tuple(rejected.components_x) == (0, 0.5, 0)
    assert tuple(rejected.components_y) == (0, 1, 0)
    assert not rejected.accepted
    assert (rejected.ui_x, rejected.uj_y, rejected.ui_y, rejected.uj_x) == (
        0.5,
        0.5,
        1.0,
        0.25,
    )
    assert x["atoms"]["x"][1] == 2
    with pytest.raises(AttributeError):
        rejected.accepted = True
    assert h.attempt(x, y, 1, 0.25, 0).accepted
    assert x.meta["energy"] == 1
    assert y.meta["energy"] == 0.25
    assert y["atoms"]["fx"][1] == 0.125


def test_attempt_rejects_incompatible_solute_without_writing():
    x = replica(2.0)
    with pytest.raises(ValueError, match="membership"):
        atv.path.Rest2(300, 0, 1, 5, 1, 0, 0).attempt(x, replica(1.0, (0, 1)), 1, 0.25, 0)
    assert x["atoms"]["x"][1] == 2


def test_singular_overlap_rejected_before_publication():
    h = atv.path.Rest2(300, 0.006, 3.1, 5, 0, 0, 0)
    x, y = replica(4.0), replica(0.0)
    x.meta["energy"] = 7.0
    with pytest.raises(RuntimeError, match="singular pair"):
        h.evaluate(y, 1)
    with pytest.raises(RuntimeError, match="singular pair"):
        h.attempt(x, y, 1, 0.25, 0)
    assert x.meta["energy"] == 7.0


def test_attempt_cancels_isolated_solvent_before_rounding():
    h = atv.path.Rest2(300, 0.006, 3.1, 5, 0, 0, 0)
    bare = h.attempt(replica(4, (1, 1)), replica(2.8, (1, 1)), 1, 0.25, 0.9)
    mask = (1, 1, 0, 0)
    wet = h.attempt(replica(4, mask), replica(2.8, mask), 1, 0.25, 0.9)
    assert wet.ui_x > 1e20
    assert wet.probability == bare.probability
    assert not wet.accepted and not bare.accepted


def test_run_exchanges_alternating_neighbors_across_calls():
    x, y, z, w = (replica(r) for r in (2.0, 1.0, 3.0, 4.0))
    h = atv.path.Rest2(300, 0, 1, 5, 1, 0, 0, replicas=[y, z, w], lambdas=[1, 0.75, 0.5, 0.25])
    decisions = h.run(frame=x, n_exchanges=3, draws=[0] * 5)
    assert all(d.accepted for d in decisions)
    assert [f["atoms"]["x"][1] for f in (x, y, z, w)] == [4, 1, 3, 2]
    last = h.run(x, 1, draws=[0])[0]
    assert last.accepted
    assert h.trace == ((3, 1, 2, 0, last),)
    assert [f["atoms"]["x"][1] for f in (x, y, z, w)] == [4, 3, 1, 2]


def test_run_retries_failed_round_without_swaps_or_lost_draws():
    slots = [replica(r) for r in (4.0, 3.5, 4.0, 0.0)]
    h = atv.path.Rest2(
        300,
        0.006,
        3.1,
        5,
        0,
        0,
        0,
        replicas=slots[1:],
        lambdas=[1, 0.8, 0.6, 0.4],
        seed=7,
    )
    slots[0].meta["energy"] = 7.0
    with pytest.raises(RuntimeError, match="singular pair"):
        h.run(slots[0], 1)
    assert [f["atoms"]["x"][1] for f in slots] == [4, 3.5, 4, 0]
    assert slots[0].meta["energy"] == 7.0
    assert h.trace == ()

    slots[3]["atoms"]["x"][1] = 3.5
    decisions = h.run(slots[0], 1)
    rng = random.Random(7)
    assert h.trace == (
        (0, 0, 1, rng.random(), decisions[0]),
        (0, 2, 3, rng.random(), decisions[1]),
    )
    assert [f["atoms"]["x"][1] for f in slots] == [3.5, 4, 3.5, 4]


def test_run_rejects_bad_replay_before_exchange():
    x, y = replica(2.0), replica(1.0)
    h = atv.path.Rest2(300, 0, 1, 5, 1, 0, 0, replicas=[y], lambdas=[1, 0.25])
    for draws in ([0], [0, 1]):
        with pytest.raises(ValueError, match="draw"):
            h.run(x, 2, draws=draws)
    assert x["atoms"]["x"][1] == 2


def test_constructor_rejects_nonadjacent_duplicate_lambdas():
    with pytest.raises(ValueError, match="distinct lambdas"):
        atv.path.Rest2(
            300,
            0,
            1,
            5,
            1,
            0,
            0,
            replicas=[replica(1), replica(2)],
            lambdas=[1, 0.5, 1],
        )


# OpenMM 8.6.1.dev-b399af4 Reference, CustomNonbondedForce and periodic
# CustomBondForce on the two configurations below. Group 0 is unshifted LJ
# plus direct Coulomb (9 Å), group 1 replaces each excluded pair with a
# spring. Each term carries lambda**(n_solute/2). Energies in eV, forces
# in eV/Å and X.T @ F in xx, yy, zz, xy, xz, yz order (no wrapped pairs).
_X = np.array([[1.2, 1.5, 1.7], [3.7, 1.8, 2.1], [2.1, 4.8, 2.5], [4.8, 5.2, 3.2], [6.8, 2.3, 4.6], [7.6, 5.1, 5.3]])
_Y = _X.copy()
_Y[1::2] += [[0.08, 0.03, -0.04], [-0.06, 0.05, 0.07], [0.03, -0.08, 0.02]]
_PIN = {
    ("x", 1): (
        0.044705138320340274,
        -0.013890324492580453,
        0.058595462812920725,
        [
            [0.0646468509310287, 0.009586484539177707, 0.009276807588719209],
            [-0.11739068559693025, 0.10231354193244051, 0.01678985175927004],
            [0.04338484479468816, -0.12277948109999155, -0.022286693313556833],
            [0.030702790974454705, 0.0001082783632624744, 0.014671748559952267],
            [0.006049700247037972, 0.10853923495008021, 0.004888266142093725],
            [-0.027393501350279285, -0.09776805868496935, -0.02333998073647841],
        ],
        [
            -0.28534039342744416,
            -0.6392112184119944,
            -0.05895374994645952,
            0.12777626408549914,
            -0.04726668608593484,
            -0.09433698047278044,
        ],
    ),
    ("x", 0.25): (
        -0.0074649439750620345,
        -0.034089892490213484,
        0.026624948515151448,
        [
            [0.01598961199471517, 0.0033985378350336864, 0.00214118151100953],
            [-0.02568882208028549, 0.022173513658719474, 0.006905514901105287],
            [0.00501971514996362, -0.031011778807939823, -0.00715671339489861],
            [0.01969016894851034, -0.006825074542436536, 0.010352228099659818],
            [0.012453783093559729, 0.11080578422175957, 0.011526491386807473],
            [-0.027464457106463374, -0.09854098236513636, -0.023768702503683497],
        ],
        [
            -0.09485104350854034,
            -0.387042500912684,
            -0.03957532659750596,
            -0.007196980628137793,
            -0.03948057790132271,
            -0.059588391667907095,
        ],
    ),
    ("y", 1): (
        0.04833215986817618,
        -0.014131799500931259,
        0.062463959369107445,
        [
            [0.09842329793009084, 0.014446631706014951, 0.012721345823595588],
            [-0.15567614471722718, 0.09954259052861346, 0.015941894495471638],
            [0.04082400477450938, -0.12671941375534362, -0.02739303195230185],
            [0.03760802337754395, 0.002216789813809207, 0.01730701109637679],
            [0.00139644512611012, 0.08698059467812691, 0.00036788648441444865],
            [-0.02257562649102712, -0.07646719297122091, -0.01894510594755661],
        ],
        [
            -0.36911163194796986,
            -0.576592092232603,
            -0.05651774884751314,
            0.14602712651745833,
            -0.042013688607649084,
            -0.08662735239554518,
        ],
    ),
    ("y", 0.25): (
        -0.010423427997679894,
        -0.03383710833598413,
        0.02341368033830423,
        [
            [0.024410200612716742, 0.004615130352871243, 0.0030194557951142417],
            [-0.035062730231869815, 0.02147048960724308, 0.006788157212664683],
            [0.002438108612839599, -0.03245071572047193, -0.00917250882439624],
            [0.022995987255730075, -0.005581271313216763, 0.011327631076704679],
            [0.007892704319898696, 0.08919869658528647, 0.007467502278086083],
            [-0.022674270569315296, -0.0772523295117121, -0.019430237538173446],
        ],
        [
            -0.10845816693064868,
            -0.3215011103447274,
            -0.03579159295426959,
            0.009210740706770483,
            -0.03376041293492037,
            -0.047971005014587356,
        ],
    ),
}


def typed_replica(label, reverse=False):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(24.0)
    atoms = molpy.Block()
    order = np.arange(6)[::-1] if reverse else np.arange(6)
    atoms.insert("tag", np.array([7, 2, 11, 4, 13, 6], np.int32)[order])
    atoms.insert("type_id", np.array([0, 1, 2, 0, 1, 2], np.uint64)[order])
    atoms.insert("solute", np.array([1, 1, 1, 0, 0, 0], np.uint64)[order])
    atoms.insert("charge", np.array([0.12, -0.18, 0.06, -0.10, 0.16, -0.06])[order])
    atoms.insert("mass", np.full(6, 12.0))
    for key, values in zip("xyz", (_X if label == "x" else _Y).T, strict=True):
        atoms.insert(key, values[order])
    frame["atoms"] = atoms
    bonds = molpy.Block()
    left, right = order[[0, 1, 2, 4]], order[[1, 2, 3, 5]]
    if reverse:
        left, right = right, left
    bonds.insert("atomi", left.astype(np.uint64))
    bonds.insert("atomj", right.astype(np.uint64))
    bonds.insert("type_id", np.array([1, 2, 2, 3], np.uint64))
    frame["bonds"] = bonds
    return frame


def typed_parameters():
    row = atv.potentials.pair.LJTypeCoeff
    return {
        "temperature": 300,
        "coeffs": [
            row(0, 0, 0.005, 2.1),
            row(1, 0, 0.007, 2.3),
            row(0, 2, 0.009, 2.5),
            row(1, 1, 0.012, 2.4),
            row(1, 2, 0.006, 2.2),
            row(2, 2, 0.008, 2.6),
        ],
        "cutoff": 9.0,
        "coulomb": 14.3996454784255,
        "bond_coeffs": {1: (0.45, 2.4), 2: (0.27, 2.9), 3: (0.36, 2.7)},
    }


def test_coeffs_preserve_sparse_ids_and_input_order():
    row = atv.potentials.pair.LJTypeCoeff
    sparse = 1_000_000_000
    values = [(sparse, 7, 0.007, 2.3, 9.0), (7, 7, 0.005, 2.1, None), (sparse, sparse, 0.012, 2.4, None)]
    h = atv.path.Rest2(300, [row(*v) for v in values], 9, 0, {})
    h.coeffs.clear()
    assert [(c.type_i, c.type_j, c.epsilon, c.sigma, c.cutoff) for c in h.coeffs] == values
    with pytest.raises(AttributeError):
        h.coeffs = []


def test_bond_coeffs_preserve_sparse_ids():
    params = typed_parameters()
    params["bond_coeffs"] = {7: (0.45, 2.4), 1_000_000_000: (0.27, 2.9)}
    h = atv.path.Rest2(**params)
    h.bond_coeffs.clear()
    assert h.bond_coeffs == params["bond_coeffs"]
    with pytest.raises(AttributeError):
        h.bond_coeffs = {}


def check_slot(frame, label, scale, reverse=False):
    energy, pair, bond, forces, virial = _PIN[label, scale]
    for key, expected in zip(("energy", "energy_pair", "energy_bond"), (energy, pair, bond), strict=True):
        assert frame.meta[key] == pytest.approx(expected, rel=1e-8, abs=0)
    actual = np.column_stack([frame["atoms"]["f" + k] for k in "xyz"])
    np.testing.assert_allclose(actual[::-1] if reverse else actual, forces, rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], virial, rtol=1e-8, atol=0)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("draw,accepted", [(0.3875594937690926, True), (0.8875594937690926, False)])
def test_attempt_typed_slots(reverse, draw, accepted):
    x, y = typed_replica("x"), typed_replica("y", reverse)
    h = atv.path.Rest2(**typed_parameters())
    d = h.attempt(x, y, 1.0, 0.25, draw)
    # Derivatives with respect to independent ss, sw and ww multipliers
    # at lambda=1, and exp(-delta/(kB*300 K)) from the four group sums.
    np.testing.assert_allclose(
        d.components_x, [0.06746353638150945, 0.0031448600185404597, -0.025903258079709623], rtol=1e-8, atol=0
    )
    np.testing.assert_allclose(
        d.components_y, [0.07635345839470621, 0.002980988139652856, -0.031002286666182884], rtol=1e-8, atol=0
    )
    np.testing.assert_allclose(
        [d.ui_x, d.uj_y, d.ui_y, d.uj_x],
        [_PIN[key][0] for key in (("x", 1), ("y", 0.25), ("y", 1), ("x", 0.25))],
        rtol=1e-8,
        atol=0,
    )
    assert d.probability == pytest.approx(0.7751189875381852, rel=1e-8, abs=0)
    assert d.accepted is accepted
    check_slot(x, "y" if accepted else "x", 1)
    check_slot(y, "x" if accepted else "y", 0.25, reverse)


@pytest.mark.parametrize("missing", [0, 1])
def test_constructor_requires_diagonal_and_cross_pairs(missing):
    params = typed_parameters()
    del params["coeffs"][missing]
    with pytest.raises(ValueError, match="diagonal and cross"):
        atv.path.Rest2(**params)


@pytest.mark.parametrize(
    "bad",
    [
        (0, 1, 0.007, 2.3),
        (0, 0, np.nan, 2),
        (0, 0, 1, np.inf),
        (0, 0, -1, 2),
        (0, 0, 1, 0),
        (0, 0, 1, 2, 8),
        (-1, 0, 1, 2),
    ],
)
def test_constructor_rejects_duplicate_or_invalid_pairs(bad):
    params = typed_parameters()
    params["coeffs"][0] = atv.potentials.pair.LJTypeCoeff(*bad)
    with pytest.raises(ValueError, match=r"duplicate|epsilon|sigma|common cutoff|nonnegative atom types"):
        atv.path.Rest2(**params)


@pytest.mark.parametrize("bad", [(np.inf, 1), (1, np.nan), (-1, 1), (1, -1)])
def test_constructor_rejects_invalid_bond_coefficients(bad):
    params = typed_parameters()
    params["bond_coeffs"][2] = bad
    with pytest.raises(ValueError, match="spring and length"):
        atv.path.Rest2(**params)


def test_evaluate_requires_type_column():
    h = atv.path.Rest2(**typed_parameters())
    with pytest.raises(RuntimeError, match=r"atoms\.type_id"):
        h.evaluate(replica(2.0), 1)


def test_evaluate_requires_every_bond_coefficient():
    params = typed_parameters()
    del params["bond_coeffs"][3]
    f = typed_replica("x")
    f.meta["energy"] = 7.0
    with pytest.raises(ValueError, match="bond type"):
        atv.path.Rest2(**params).evaluate(f, 1)
    assert f.meta["energy"] == 7.0


def test_evaluate_rejects_duplicate_endpoints_even_with_distinct_types():
    f = typed_replica("x")
    f["bonds"]["atomi"][1] = 1
    f["bonds"]["atomj"][1] = 0
    with pytest.raises(ValueError, match="unique bonds"):
        atv.path.Rest2(**typed_parameters()).evaluate(f, 1)


def test_evaluate_typed_across_periodic_face_and_rebuild():
    h = atv.path.Rest2(**typed_parameters())
    f = typed_replica("x")
    for shift in (0.0, -3.0, -3.02, 0.0):
        f["atoms"]["x"][:] = (_X[:, 0] + shift) % 24
        assert h.evaluate(f, 0.25) == pytest.approx(_PIN["x", 0.25][0], rel=1e-8, abs=0)
        check_slot(f, "x", 0.25)


@pytest.mark.parametrize(
    "block,kind,error", [("atoms", 1, "atom type"), ("atoms", 8, "missing LJ"), ("bonds", 2, "topology")]
)
def test_attempt_rejects_mismatched_types_atomically(block, kind, error):
    x, y = typed_replica("x"), typed_replica("y")
    x.meta["energy"] = 7.0
    y.meta["energy"] = 8.0
    y[block]["type_id"][0] = kind
    with pytest.raises(ValueError, match=error):
        atv.path.Rest2(**typed_parameters()).attempt(x, y, 1, 0.25, 0)
    assert x.meta["energy"] == 7.0 and y.meta["energy"] == 8.0
    np.testing.assert_array_equal(x["atoms"]["x"], _X[:, 0])
    np.testing.assert_array_equal(y["atoms"]["x"], _Y[:, 0])


def test_run_stages_typed_round_before_publishing():
    x, y, z, w = (typed_replica(label) for label in ("x", "y", "x", "y"))
    h = atv.path.Rest2(**typed_parameters(), replicas=[y, z, w], lambdas=[1, 0.25, 0.5, 0.125])
    w["bonds"]["type_id"][0] = 2
    x.meta["energy"] = 7.0
    with pytest.raises(ValueError, match="topology"):
        h.run(x, 1, draws=[0.0, 0.0])
    assert h.trace == ()
    assert x.meta["energy"] == 7.0
    np.testing.assert_array_equal(x["atoms"]["x"], _X[:, 0])
    w["bonds"]["type_id"][0] = 1
    assert all(d.accepted for d in h.run(x, 1, draws=[0.0, 0.0]))
    check_slot(x, "y", 1)
    check_slot(y, "x", 0.25)
