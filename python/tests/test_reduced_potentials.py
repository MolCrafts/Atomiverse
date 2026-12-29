"""Fixed-topology target energies and provenance for multistate reweighting."""

from dataclasses import FrozenInstanceError
from pathlib import Path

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
