"""Joint solvation measurements at the public sampling entry point."""

from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")
import atomiverse as atv
from atomiverse._binding import _cpp

pytestmark = pytest.mark.skipif(not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")


def _frame(dx=0.0):
    frame = molpy.Frame()
    atv.units.annotate(frame, "real")
    frame.box = molpy.Box.cube(30)
    atoms = molpy.Block()
    atoms.insert("tag", np.array([3, 1, 4, 2], np.int32))
    atoms.insert("mass", np.full(4, 12.0))
    atoms.insert("type_id", np.zeros(4, np.uint32))
    atoms.insert("charge", np.array([0.45, -0.45, -0.32, 0.32]))
    atoms.insert("group_mask", np.array([1, 1, 2, 2], np.uint64))
    atoms.insert("x", np.array([1.0, 4.4, 28.3 + dx, 29.4 + dx]))
    atoms.insert("y", np.array([2.5, 3.1, 4.9, 8.3]))
    atoms.insert("z", np.array([3.0, 3.6, 4.5, 3.9]))
    frame["atoms"] = atoms
    frame.meta["step"] = 81
    frame.meta["trajectory_id"] = "run"
    frame.meta["energy"] = -99.0
    return frame


def _measure(windows, **params):
    options = {
        "neighbor": atv.neighbor.NeighborList(8, 0.3),
        "charge_grid": (1, 0.4, 0),
        "lj_grid": (1, 0.65, 0),
        "epsilon": 0.5,
        "sigma": 3,
        "sigma_c": 2.8,
        "cutoff": 8,
        "temperature": 300,
        "units": "real",
    }
    options.update(params)
    return list(atv.sampling.solvation_windows(windows=windows, **options))


# OpenMM 8.6.1.dev-b399af4 Reference, three CustomNonbondedForce groups
# SS, WW, SW on _frame(dx), CutoffPeriodic 0.8 nm, no switch or tail.
# Only SW declares c,l. Both are 1 in the other groups. In nm and kJ/mol,
# c*K*q1*q2*(Dc^(-1/6)-1/.8)+l*8.368*(t^2-t-(.30/.8)^12+(.30/.8)^6)
# Db=r^6+.5*sigma_b^6*(1-b)^2, sigma_c=.28, t=.30^6/Dl, sigma_l=.30.
# K=8.9875517923e9*(1.602176634e-19)^2*6.02214076e23*1e6.
# Axes: displacement, decoupling target, then c,l, getPotentialEnergy by
# group and total, getEnergyParameterDerivatives, U/kBT and getForces (real).
@pytest.mark.parametrize("reverse", [False, True])
def test_solvation_windows_against_reference(reverse):
    pins = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/solvation_windows.npy")
    frames = [_frame(dx) for dx in (0.0, 0.13, 12.0, 15.0)]
    samples = list(enumerate(frames))
    if reverse:
        pins = pins[:, ::-1]
    records = _measure(
        [samples] * 5,
        charge_grid=(0, 0.4, 1) if reverse else (1, 0.4, 0),
        lj_grid=(0, 0.65, 1) if reverse else (1, 0.65, 0),
    )
    assert len(records) == 20
    for n, record in enumerate(records):
        source, index = divmod(n, 4)
        assert record.meta["source_index"] == source and record.meta["sample_id"] == index
        assert record.meta["direction"] == ("hydrate" if reverse else "decouple")
        assert record.meta["step"] == 81 and record.meta["trajectory_id"] == "run"
        assert record.meta["units_style"] == "real" and record.meta["temperature"] == 300
        block = record["solvation"]
        np.testing.assert_array_equal(block["state"], np.arange(5))
        actual = np.column_stack([block[k] for k in ("c", "l", "ss", "ww", "sw", "energy", "dU_dc", "dU_dl", "u")])
        force = np.column_stack([record["atoms"]["f" + axis] for axis in "xyz"])
        expected = pins[index]
        for values, pin in ((actual, expected[:, :9]), (force.ravel(), expected[source, 9:])):
            np.testing.assert_array_less(np.abs(values - pin), np.where(pin == 0, 1e-10, 1e-8 * np.abs(pin)))
        assert record.meta["energy"] == pytest.approx(expected[source, 5], rel=1e-8)
        if index == 3:
            assert np.all(actual[:, [4, 6, 7]] == 0) and np.ptp(block["u"]) == 0
        assert frames[index].meta["energy"] == -99 and "fx" not in frames[index]["atoms"]
        assert "solvation" not in frames[index]


@pytest.mark.parametrize(
    "param, value",
    [
        ("charge_grid", []),
        ("charge_grid", (1, 0.6, 0.6, 0)),
        ("charge_grid", (1, 0.2, 0.4, 0)),
        ("charge_grid", (0, 1)),
        ("lj_grid", (0.9, 0.65, 0)),
        ("lj_grid", (1, np.nan, 0)),
        ("lj_grid", (1, 0.1)),
        ("power", (1, 0.5)),
        ("alpha", (np.inf, 1)),
        ("temperature", 0),
    ],
)
def test_solvation_windows_reject_invalid_parameter(param, value):
    with pytest.raises(ValueError, match=r"grids|coefficients|temperature"):
        _measure([[(0, _frame())]] * 5, **{param: value})


@pytest.mark.parametrize("field", ["tag", "charge", "group_mask"])
def test_solvation_windows_require_fields(field):
    frame = _frame()
    del frame["atoms"][field]
    with pytest.raises(ValueError, match=field):
        _measure([[(0, frame)]] * 5)


@pytest.mark.parametrize("mask", [[1, 1, 1, 1], [2, 2, 2, 2], [1, 2, 2, 2], [1, 1, 2, 3], [0, 1, 2, 2]])
def test_solvation_windows_reject_invalid_partition(mask):
    frame = _frame()
    frame["atoms"]["group_mask"] = np.array(mask, np.uint64)
    with pytest.raises(ValueError, match="group_mask"):
        _measure([[(0, frame)]] * 5)


@pytest.mark.parametrize("change", ["charge", "group_mask", "units", "box", "duplicate"])
def test_solvation_windows_keep_hamiltonian_and_identity_fixed(change):
    second = _frame()
    match = "changed"
    if change == "group_mask":
        second["atoms"][change] = np.array([2, 2, 1, 1], np.uint64)
    elif change == "charge":
        second["atoms"][change] = np.zeros(4)
    elif change == "units":
        second.meta["units_style"] = "metal"
        match = "unit style"
    elif change == "box":
        second.box = molpy.Box.cube(32)
    else:
        match = "duplicate"
    with pytest.raises(ValueError, match=match):
        _measure([[(0, _frame()), (int(change != "duplicate"), second)]] * 5)


def test_solvation_windows_require_covering_neighbor():
    samples = [[(0, _frame())]] * 5
    with pytest.raises(TypeError, match="NeighborList"):
        _measure(samples, neighbor=None)
    with pytest.raises((ValueError, RuntimeError), match=r"cutoff|NeighborList"):
        _measure(samples, neighbor=atv.neighbor.NeighborList(7, 0.1))


def test_solvation_windows_reject_overlap_even_at_decoupled_source():
    frame = _frame()
    for axis in "xyz":
        values = frame["atoms"][axis].copy()
        values[2] = values[0]
        frame["atoms"][axis] = values
    with pytest.raises(RuntimeError, match="singular"):
        _measure([[], [], [], [], [(1, frame)]])


def test_solvation_windows_reject_bonded_topology():
    frame = _frame()
    frame["bonds"] = molpy.Block({"atomi": np.array([1], np.uint64), "atomj": np.array([3], np.uint64)})
    with pytest.raises(ValueError, match="bonded"):
        _measure([[(0, frame)]] * 5)


@pytest.mark.parametrize("count", [4, 6])
def test_solvation_windows_require_one_stream_per_state(count):
    with pytest.raises(ValueError, match="zip"):
        _measure([[]] * count)


@pytest.mark.parametrize("bad", [np.inf, np.nan])
def test_solvation_windows_reject_nonfinite_charges(bad):
    frame = _frame()
    frame["atoms"]["charge"][2] = bad
    with pytest.raises((ValueError, RuntimeError), match="finite"):
        _measure([[(0, frame)]] * 5)
