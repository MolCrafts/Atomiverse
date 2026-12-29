"""Single-pass soft-core measurements on supplied thermodynamic integration windows."""

from dataclasses import FrozenInstanceError
from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp

pytestmark = pytest.mark.skipif(not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")

_WINDOWS = (("A", 0.0, 290, (3, 8)), ("B", 0.17, 301, (1,)), ("C", 0.68, 315, (4, 7, 9)), ("D", 1.0, 320, (2,)))


def _frame(i, *, charged=True):
    frame = molpy.Frame()
    atv.units.annotate(frame, "real")
    frame.box = molpy.Box.cube(30.0)
    atoms = molpy.Block()
    atoms.insert("x", np.array([1.0, 3.9 + 0.03 * i, 2.1]))
    atoms.insert("y", np.array([1.5, 2.3, 5.4]))
    atoms.insert("z", np.array([1.2, 1.9, 4.1 + 0.02 * i]))
    atoms.insert("tag", np.array([3, 1, 2], dtype=np.int32))
    atoms.insert("type_id", np.zeros(3, dtype=np.uint32))
    atoms.insert("mass", np.full(3, 12.0))
    if charged:
        atoms.insert("charge", np.array([0.6, -0.4, -0.2]))
    frame["atoms"] = atoms
    frame.meta["energy"] = -99.0
    frame.meta["stress"] = list(range(6))
    return frame


# OpenMM 8.6.1.dev-b399af4 Reference, CustomNonbondedForce, CutoffPeriodic,
# no switching or tail. _frame(i) converted from Å to nm, _WINDOWS in order. With S = r^6 +
# 0.5*0.3^6*(1-lam)^p and t = 0.3^6/S, the energies in kJ/mol were
# lam*4*2.092*(t^2-t-(0.3/0.8)^12+(0.3/0.8)^6) and
# lam*K*q1*q2*(S^(-1/6)-1/0.8), K = 8.9875517923e9*(1.602176634e-19)^2*6.02214076e23*1e6.
# Axes: LJ/Coulomb, p in {1, 2}, sample, then getPotentialEnergy(),
# getEnergyParameterDerivatives()['lam'] and getForces() in kcal/mol and Å.
@pytest.mark.parametrize("power", [1, 2])
@pytest.mark.parametrize("coulomb", [False, True])
def test_window_records_against_reference(power, coulomb):
    path = Path(__file__).resolve().parents[2] / "tests/data/reference/ti_window_records.npy"
    reference = np.load(path)[int(coulomb), power - 1]
    pair = atv.potentials.pair
    term = pair.CoulSoft(8, 3, p=power) if coulomb else pair.LJSoft(0.5, 3, 8, p=power)
    neighbor = atv.neighbor.NeighborList(8, 0.3)
    driver = atv.Evaluate(units="real").set_neighbor(neighbor).set_evaluator(term)
    windows = ((s, lam, t, ((i, _frame(i)) for i in ids)) for s, lam, t, ids in _WINDOWS)
    records = list(atv.sampling.ti_window_records(term, neighbor, windows, units="real"))
    labels = [(i, lam, s, t, "real") for s, lam, t, ids in _WINDOWS for i in ids]
    for row, expected, pin in zip(records, labels, reference, strict=True):
        assert isinstance(row, atv.sampling.TIRecord)
        assert (row.sample_id, row.lambda_, row.state, row.temperature, row.units_style) == expected
        term.set_lambda(row.lambda_)
        frame = _frame(row.sample_id)
        driver.run(frame)
        force = np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])
        actual = np.r_[row.energy, row.dU_dlambda, force.ravel()]
        assert np.all(np.abs(actual - pin) <= np.where(pin == 0, 1e-10, 1e-8 * np.abs(pin)))
    with pytest.raises(FrozenInstanceError):
        records[0].energy = 1


@pytest.fixture
def neighbor():
    return atv.neighbor.NeighborList(8, 0.3)


@pytest.fixture
def term():
    return atv.potentials.pair.CoulSoft(8, 3, lambda_=0.3)


@pytest.mark.parametrize("stop", ["exhaust", "error", "close"])
def test_window_records_leave_mounted_term_and_repeated_frame_unchanged(term, neighbor, stop):
    frame = _frame(3)
    before = frame.copy()
    owner = atv.Evaluate(units="real").set_neighbor(neighbor).set_evaluator(term)
    owner.run(frame.copy())
    derivative = term.dU_dlambda()

    def samples():
        yield "1", frame
        if stop == "error":
            raise RuntimeError("interrupted source")
        yield 1, frame

    windows = [("cold", 0.0, 295, samples()), ("warm", 0.7, 310, [(1, frame)])]
    records = atv.sampling.ti_window_records(term, neighbor, windows, units="real")
    first = next(records)
    assert (first.sample_id, first.state, first.energy) == ("1", "cold", 0)
    assert term.lambda_ == 0.3 and term.dU_dlambda() == derivative
    if stop == "close":
        records.close()
    elif stop == "error":
        with pytest.raises(RuntimeError, match="interrupted source"):
            next(records)
    else:
        second, third = records
        assert second.sample_id == third.sample_id == 1
        assert second.energy == first.energy and third.energy != first.energy
        assert third.state == "warm"
    assert term.lambda_ == 0.3 and term.dU_dlambda() == derivative
    assert frame.meta.copy() == before.meta.copy()
    for field in ("matrix", "origin", "pbc"):
        np.testing.assert_array_equal(getattr(frame.box, field), getattr(before.box, field))
    assert set(frame["atoms"]) == set(before["atoms"])
    for key in before["atoms"]:
        np.testing.assert_array_equal(frame["atoms"][key], before["atoms"][key], strict=True)


@pytest.mark.parametrize("coupling", [-0.1, 1.1, np.inf, np.nan, 1.0])
def test_window_records_validate_coupling_even_for_empty_window(neighbor, coupling):
    pair = atv.potentials.pair.LJSoft(0.5, 3, 8, p=0.5, lambda_=0.2)
    with pytest.raises(ValueError, match="lambda"):
        list(atv.sampling.ti_window_records(pair, neighbor, [("a", coupling, 300, [])]))
    assert pair.lambda_ == 0.2


@pytest.mark.parametrize("temperature", [0, -1, np.nan, np.inf])
def test_window_records_reject_invalid_temperature(term, neighbor, temperature):
    with pytest.raises(ValueError, match="thermal energy"):
        list(atv.sampling.ti_window_records(term, neighbor, [("a", 0, temperature, [])]))


@pytest.mark.parametrize("key", [None, True, 0.5, " ", 1])
def test_window_records_reject_invalid_or_duplicate_ids(term, neighbor, key):
    frame = _frame(1)
    windows = [("a", 0, 300, [(1, frame), (key, frame)])]
    with pytest.raises(ValueError, match="snapshot ID"):
        list(atv.sampling.ti_window_records(term, neighbor, windows, units="real"))


@pytest.mark.parametrize("change", ["unit style", "LJ reference", "topology"])
def test_window_records_require_compatible_snapshots_across_windows(term, neighbor, change):
    first, second = _frame(1), _frame(2)
    atv.units.annotate(first, "lj")
    if change == "LJ reference":
        atv.units.annotate(second, "lj", reference=atv.units.ReducedReference("argon", 6.63e-26, 3.4e-10, 1.65e-21))
    elif change == "topology":
        atv.units.annotate(second, "lj")
        second["atoms"]["charge"][0] = 0.1
    windows = [("a", 0, 1, [(1, first)]), ("b", 1, 1, [(1, second)])]
    records = atv.sampling.ti_window_records(term, neighbor, windows, units="lj")
    assert next(records).energy == 0
    with pytest.raises(ValueError, match=change):
        next(records)


def test_window_records_require_charges_for_coulomb(term, neighbor):
    frame = _frame(1, charged=False)
    windows = [("a", 0.4, 300, [(1, frame)])]
    with pytest.raises(RuntimeError, match="charge"):
        next(atv.sampling.ti_window_records(term, neighbor, windows, units="real"))
    assert frame.meta["energy"] == -99
    assert term.lambda_ == 0.3


def test_window_records_require_soft_term(neighbor):
    with pytest.raises(TypeError, match="LJSoft"):
        list(atv.sampling.ti_window_records(object(), neighbor, []))


@pytest.mark.parametrize("label", [None, 1, " "])
def test_window_records_require_state_label(term, neighbor, label):
    with pytest.raises(ValueError, match="state label"):
        list(atv.sampling.ti_window_records(term, neighbor, [(label, 0, 300, [])]))
