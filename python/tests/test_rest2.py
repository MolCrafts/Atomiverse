"""Replay REST2 on borrowed, independently ordered Frames."""

import random

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD", "ATV_BUILD_PATH")

from atomiverse.path import REST2, Rest2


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
    h = Rest2(300, 0, 1, 5, 1, 0, 0)
    f = replica(2.0)
    assert h.evaluate(f, 0.25) == 0.25
    assert f.meta["energy"] == 0.25
    assert f.meta["stress"][0] == 0.25
    np.testing.assert_array_equal(f["atoms"]["fx"], [-0.125, 0.125])


def test_attempt_records_trials_and_refreshes_slots():
    h = Rest2(300, 0, 1, 5, 1, 0, 0)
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
        Rest2(300, 0, 1, 5, 1, 0, 0).attempt(x, replica(1.0, (0, 1)), 1, 0.25, 0)
    assert x["atoms"]["x"][1] == 2


def test_singular_overlap_rejected_before_publication():
    h = Rest2(300, 0.006, 3.1, 5, 0, 0, 0)
    x, y = replica(4.0), replica(0.0)
    x.meta["energy"] = 7.0
    with pytest.raises(RuntimeError, match="singular pair"):
        h.evaluate(y, 1)
    with pytest.raises(RuntimeError, match="singular pair"):
        h.attempt(x, y, 1, 0.25, 0)
    assert x.meta["energy"] == 7.0


def test_attempt_cancels_isolated_solvent_before_rounding():
    h = Rest2(300, 0.006, 3.1, 5, 0, 0, 0)
    bare = h.attempt(replica(4, (1, 1)), replica(2.8, (1, 1)), 1, 0.25, 0.9)
    mask = (1, 1, 0, 0)
    wet = h.attempt(replica(4, mask), replica(2.8, mask), 1, 0.25, 0.9)
    assert wet.ui_x > 1e20
    assert wet.probability == bare.probability
    assert not wet.accepted and not bare.accepted


def test_run_exchanges_alternating_neighbors_across_calls():
    x, y, z, w = (replica(r) for r in (2.0, 1.0, 3.0, 4.0))
    h = REST2(300, 0, 1, 5, 1, 0, 0, replicas=[y, z, w], lambdas=[1, 0.75, 0.5, 0.25])
    decisions = h.run(frame=x, n_exchanges=3, draws=[0] * 5)
    assert all(d.accepted for d in decisions)
    assert [f["atoms"]["x"][1] for f in (x, y, z, w)] == [4, 1, 3, 2]
    last = h.run(x, 1, draws=[0])[0]
    assert last.accepted
    assert h.trace == ((3, 1, 2, 0, last),)
    assert [f["atoms"]["x"][1] for f in (x, y, z, w)] == [4, 3, 1, 2]


def test_run_retries_failed_round_without_swaps_or_lost_draws():
    slots = [replica(r) for r in (4.0, 3.5, 4.0, 0.0)]
    h = Rest2(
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
    h = Rest2(300, 0, 1, 5, 1, 0, 0, replicas=[y], lambdas=[1, 0.25])
    for draws in ([0], [0, 1]):
        with pytest.raises(ValueError, match="draw"):
            h.run(x, 2, draws=draws)
    assert x["atoms"]["x"][1] == 2


def test_constructor_rejects_nonadjacent_duplicate_lambdas():
    with pytest.raises(ValueError, match="distinct lambdas"):
        Rest2(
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
