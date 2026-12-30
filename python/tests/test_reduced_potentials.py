"""Fixed-topology target energies and provenance for multistate reweighting."""

from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest.mock import patch

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp
from atomiverse.sampling import reduced_potentials
from test_ti_window_records import _frame

_STATES = (("A", 0.0, 280), ("B", 0.3, 300), ("C", 0.75, 325), ("D", 1.0, 350))
_SAMPLES = (("C", 1, "t2"), ("A", 1, "t0"), ("B", 1, "t1"), ("C", 2, "t2"), ("A", 2, "t0"), ("C", 1, "t3"))


def _contents(frame):
    blocks = frame.keys()
    return (
        frame.meta.copy(),
        tuple(np.asarray(getattr(frame.box, key)).tobytes() for key in ("matrix", "origin", "pbc")),
        {block: {k: (frame[block][k].dtype, frame[block][k].tobytes()) for k in frame[block]} for block in blocks},
    )


# OpenMM 8.6.1.dev-b399af4 Reference, CustomNonbondedForce CutoffPeriodic, no switch or tail.
# _frame(n, charged=False) in nm, t=1/((r/0.3)^6+0.5*(1-lam)^2), c=(0.3/0.8)^6,
# 4*2.092*lam*(t^2-t-c^2+c) kJ/mol. Each _SAMPLES row contains the four _STATES
# getPotentialEnergy() values (kcal/mol), U/(R*T), getForces() (kcal/mol/Å,
# atom then xyz), then (U_C-U_B)/(R*300) and its reverse, using MOLAR_GAS_CONSTANT_R.
@pytest.mark.skipif(not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")
def test_reduced_potentials_against_reference():
    pins = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/reduced_potentials.npy")
    states = []
    for label, lam, temperature in _STATES:
        term = atv.potentials.pair.LJSoft(0.5, 3, 8, alpha=0.5, p=2, lambda_=lam)
        driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(8, 0.3)).set_evaluator(term)
        states.append((label, driver, temperature))
    samples = []
    for n, (source, key, trajectory) in enumerate(_SAMPLES):
        frame = _frame(n, charged=False)
        frame.meta["trajectory_id"] = trajectory
        frame.meta["step"] = n
        for axis in "xyz":
            frame["atoms"].insert("f" + axis, np.full(3, -97.0))
        samples.append((source, key, frame))
    before = [_contents(f) for _, _, f in samples]
    records = list(reduced_potentials(iter(states), iter(samples)))
    b, c = states[1][1], states[2][1]
    for n, (row, ids, sample, pin) in enumerate(zip(records, _SAMPLES, samples, pins, strict=True)):
        _, key, frame = sample
        assert isinstance(row, atv.sampling.ReducedPotentialRecord)
        assert (row.source, row.sample_id, row.trajectory_id) == ids
        assert (row.step, row.units_style) == (n, "real")
        assert row.state_ids == ("A", "B", "C", "D")
        assert row.temperatures == (280, 300, 325, 350)
        assert len(row.energies) == len(row.reduced_potentials) == 4
        forces = []
        for _, driver, _ in states:
            snapshot = frame.copy()
            driver.run(snapshot)
            forces.extend(np.column_stack([snapshot["atoms"]["f" + axis] for axis in "xyz"]).ravel())
        pair = [(key, frame)]
        forward, reverse = atv.sampling.bidirectional_work(b, c, pair, pair, temperature=300)
        actual = np.array([*row.energies, *row.reduced_potentials, *forces, forward.work, reverse.work])
        assert np.all(np.abs(actual - pin) <= np.where(pin == 0, 1e-10, 1e-8 * np.abs(pin)))
        common = [("B", b, 300), ("C", c, 300)]
        for sign, entry, work in ((1, "B", forward), (-1, "C", reverse)):
            ub, uc = next(reduced_potentials(common, [(entry, key, frame)])).reduced_potentials
            assert sign * (uc - ub) == pytest.approx(work.work, rel=1e-12, abs=0)
        assert _contents(frame) == before[n]
    with pytest.raises(FrozenInstanceError):
        records[0].source = "D"


@pytest.fixture
def replicas(bonded_frame):
    # One unit bond, zero rest length, U = k*r^2 = 2 in LJ units.
    bonded_frame.meta["trajectory_id"] = 0
    bonded_frame.meta["energy"] = -99.0
    driver = atv.Evaluate(units="lj").set_evaluator(atv.potentials.bond.Harmonic([2.0], [0.0]))
    return [("cold", driver, 0.5), ("hot", driver, 2.0)]


def test_temperature_replicas_and_changed_box(replicas, bonded_frame):
    driver = replicas[0][1]
    bonded_frame["atoms"]["x"][1] = 19.0
    stream = reduced_potentials(replicas, [("cold", i, bonded_frame) for i in range(2)])
    with patch.object(driver, "run", wraps=driver.run) as run:
        first = next(stream)
        assert first.trajectory_id == 0 and first.step is None
        assert first.energies == pytest.approx((2, 2), rel=1e-12)
        assert first.reduced_potentials == pytest.approx((4, 1), rel=1e-12)
        assert run.call_count == 1
        replicas.clear()
        bonded_frame.box = molpy.Box.cube(21.0)
        before = _contents(bonded_frame)
        second = next(stream)
        assert second.energies == pytest.approx((8, 8), rel=1e-12)
        assert second.reduced_potentials == pytest.approx((16, 4), rel=1e-12)
        assert run.call_count == 2
        assert _contents(bonded_frame) == before


@pytest.mark.parametrize("stop", ["error", "close"])
def test_stream_boundary(replicas, bonded_frame, stop):
    before = _contents(bonded_frame)

    def samples():
        yield "cold", "one", bonded_frame
        raise RuntimeError("interrupted")

    stream = reduced_potentials(replicas, samples())
    assert next(stream).sample_id == "one"
    if stop == "close":
        stream.close()
    else:
        with pytest.raises(RuntimeError, match="interrupted"):
            next(stream)
    assert _contents(bonded_frame) == before


def test_source_changes_style_before_first_evaluation(replicas, bonded_frame):
    # A native driver locks its style as soon as it runs. A source can
    # still change it after the target table is read, before yielding.
    def samples():
        replicas[0][1].set_units("real")
        yield "hot", "one", bonded_frame

    before = _contents(bonded_frame)
    with pytest.raises(ValueError, match="target unit style changed"):
        next(reduced_potentials(replicas, samples()))
    assert _contents(bonded_frame) == before


@pytest.mark.parametrize("temp", [0.0, -1, float("inf"), float("nan"), 1e-320])
def test_invalid_temperature_without_samples(replicas, temp):
    states = [replicas[0], ("empty", replicas[1][1], temp)]
    with pytest.raises(ValueError, match="thermal energy"):
        list(reduced_potentials(states, []))


def test_target_contract(replicas):
    a, b = replicas
    for states in (
        [],
        [a],
        [b, b],
        [a, (" ", b[1], 1)],
        [a, ("other", object(), 1)],
        [a, ("other", atv.Evaluate(units="real"), 1)],
    ):
        with pytest.raises(ValueError, match="state"):
            list(reduced_potentials(states, []))


@pytest.mark.parametrize("key", [" ", False, 1.5])
def test_invalid_identifiers(replicas, bonded_frame, key):
    with pytest.raises(ValueError, match="snapshot ID"):
        next(reduced_potentials(replicas, [("cold", key, bonded_frame)]))
    bonded_frame.meta["trajectory_id"] = key
    with pytest.raises(ValueError, match="trajectory"):
        next(reduced_potentials(replicas, [("cold", 1, bonded_frame)]))


def test_unknown_source_and_duplicate_sample(replicas, bonded_frame):
    with pytest.raises(ValueError, match="unknown source"):
        next(reduced_potentials(replicas, [("other", 1, bonded_frame)]))
    sample = ("cold", 1, bonded_frame)
    with pytest.raises(ValueError, match="duplicate"):
        list(reduced_potentials(replicas, [sample, ("hot", 1, bonded_frame), sample]))
    del bonded_frame.meta["trajectory_id"]
    with pytest.raises(ValueError, match="trajectory"):
        next(reduced_potentials(replicas, [sample]))


@pytest.mark.parametrize("change", ["units", "reference", "bond", "identity"])
def test_validate_across_sources_and_trajectories(replicas, bonded_frame, change):
    scales = atv.units.ReducedReference("argon", 6.63e-26, 3.4e-10, 1.65e-21)
    atv.units.annotate(bonded_frame, "lj", reference=scales)
    other = bonded_frame.copy()
    other.meta["trajectory_id"] = 1
    match = "topology"
    if change == "units":
        del other.meta["units_style"]
        match = "unit style"
    elif change == "reference":
        other.meta["units_lj_energy_j"] *= 2
        match = "LJ reference"
    elif change == "bond":
        other["bonds"]["atomj"][0] = 2
    else:
        other["atoms"]["mass"][0] *= 2
    before = _contents(other)
    with pytest.raises(ValueError, match=match):
        list(reduced_potentials(replicas, [("cold", 0, bonded_frame), ("hot", 0, other)]))
    assert _contents(other) == before


@pytest.mark.parametrize("value", [None, float("nan"), 1e308])
def test_invalid_energy_is_not_published(replicas, bonded_frame, value):
    before = _contents(bonded_frame)

    def evaluate(snapshot):
        assert "energy" not in snapshot.meta
        snapshot["atoms"]["x"][0] = 3.0
        if value is not None:
            snapshot.meta["energy"] = value

    with patch.object(replicas[0][1], "run", evaluate), pytest.raises(ValueError, match="energy"):
        next(reduced_potentials(replicas, [("cold", 1, bonded_frame)]))
    assert _contents(bonded_frame) == before
