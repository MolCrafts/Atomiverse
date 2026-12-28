"""Public fixed-topology work measurements."""

from dataclasses import FrozenInstanceError
from unittest.mock import patch

import molpy
import numpy as np
import pytest
from _domains import built, needs, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp
from atomiverse.sampling import bidirectional_work
from atomiverse.units import ReducedReference, annotate, from_style


@pytest.fixture
def frame():
    f = molpy.Frame()
    f.meta["units_style"] = "real"
    f.meta["step"] = 17
    f.meta["trajectory_id"] = "replica"
    f.meta["energy"] = -99.0
    f.box = molpy.Box.cube(32.0)
    atoms = molpy.Block()
    atoms.insert("x", np.array([2.0, 4.0]))
    for key in ("y", "z", "mass"):
        atoms.insert(key, np.ones(2))
    atoms.insert("type_id", np.ones(2, dtype=np.uint32))
    f["atoms"] = atoms
    bonds = molpy.Block()
    for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 1)):
        bonds.insert(key, np.array([value], dtype=np.uint32))
    f["bonds"] = bonds
    return f


def _assert_unchanged(frame, before):
    assert frame.meta["energy"] == -99 and frame.meta["step"] == 17
    assert "fx" not in frame["atoms"]
    np.testing.assert_array_equal(frame["atoms"]["x"], [2, 4])
    assert frame.meta.copy() == before.meta.copy()
    for field in ("matrix", "origin", "pbc"):
        np.testing.assert_array_equal(
            getattr(frame.box, field), getattr(before.box, field)
        )
    blocks = before.keys()
    assert frame.keys() == blocks
    for block in blocks:
        assert set(frame[block]) == set(before[block])
        for key in before[block]:
            np.testing.assert_array_equal(
                frame[block][key], before[block][key], strict=True
            )


DEVICES = ["cpu", "cuda"] if hasattr(_cpp, "_CudaEvaluate") else ["cpu"]
HARMONIC_DEVICES = DEVICES if built("ATV_BUILD_MD") else ["cpu"]


@pytest.mark.parametrize("device", HARMONIC_DEVICES)
def test_bidirectional_work_preserves_identity_and_inputs(frame, device):
    a, b = (
        atv.Evaluate(device, units="real").set_evaluator(
            atv.potentials.bond.Harmonic([0.0, k], [0.0, 0.0])
        )
        for k in (1.0, 0.5)
    )
    samples = [(0, frame)]
    before = frame.copy()
    first, second = bidirectional_work(
        a, b, samples, samples, temperature=300, endpoint_a="hard", endpoint_b="soft"
    )
    assert (first.source, first.direction) == ("hard", "forward")
    assert (second.source, second.direction) == ("soft", "reverse")
    for record in (first, second):
        assert (record.snapshot_id, record.step, record.trajectory_id) == (
            0,
            17,
            "replica",
        )
        assert (record.energy_a, record.energy_b) == pytest.approx((4.0, 2.0), rel=1e-9)
        assert record.thermal_energy == from_style("real").thermal_energy(300)
    assert first.work == pytest.approx(-2 / first.thermal_energy, rel=1e-9)
    assert second.work == -first.work
    with pytest.raises(FrozenInstanceError):
        first.work = 1
    assert next(bidirectional_work(a, a, samples, [], temperature=300)).work == 0
    _assert_unchanged(frame, before)


@pytest.mark.parametrize("temperature", [0, -1, float("inf"), float("nan")])
def test_bidirectional_work_invalid_temperature(temperature):
    a = atv.Evaluate()
    with pytest.raises(ValueError, match="thermal energy"):
        list(bidirectional_work(a, a, [], [], temperature=temperature))


@pytest.fixture
def endpoint():
    return atv.Evaluate(units="real").set_evaluator(
        atv.potentials.bond.Harmonic([0.0, 1.0], [0.0, 0.0])
    )


def test_bidirectional_work_invalid_input(frame, endpoint):
    samples = [("one", frame)]
    with pytest.raises(ValueError, match="distinct"):
        list(
            bidirectional_work(
                endpoint, endpoint, [], [], temperature=300, endpoint_b="A"
            )
        )
    with pytest.raises(ValueError, match="unit style"):
        list(
            bidirectional_work(
                endpoint, atv.Evaluate(units="lj"), [], [], temperature=300
            )
        )
    with pytest.raises(ValueError, match="duplicate"):
        list(bidirectional_work(endpoint, endpoint, samples * 2, [], temperature=300))
    with pytest.raises(ValueError, match="snapshot ID"):
        list(bidirectional_work(endpoint, endpoint, [("", frame)], [], temperature=300))
    frame.meta["units_style"] = "metal"
    with pytest.raises(ValueError, match="snapshot unit"):
        list(bidirectional_work(endpoint, endpoint, samples, [], temperature=300))


@pytest.mark.parametrize("device", HARMONIC_DEVICES)
@pytest.mark.parametrize(
    "change",
    [
        "atom",
        "bond",
        "bond_type",
        "units",
        "unannotated",
        "energy",
        "missing",
        "added",
        "incomplete",
    ],
)
def test_bidirectional_work_rejects_incompatible_snapshot_before_evaluation(
    frame, device, change
):
    a = atv.Evaluate(device, units="lj").set_evaluator(
        atv.potentials.bond.Harmonic([0.0, 1.0], [0.0, 0.0])
    )
    reference = ReducedReference("argon", 6.63e-26, 3.4e-10, 1.65e-21)
    annotate(frame, "lj", reference=None if change == "added" else reference)
    reverse = frame.copy()
    error = "LJ reference"
    if change == "atom":
        reverse["atoms"]["type_id"][0] = 0
        error = "topology"
    elif change == "bond":
        reverse["bonds"]["atomj"][0] = 0
        error = "topology"
    elif change == "bond_type":
        reverse["bonds"]["type_id"][0] = 0
        error = "topology"
    elif change == "unannotated":
        del reverse.meta["units_style"]
        error = "snapshot unit"
    elif change == "units":
        reverse.meta["units_style"] = "real"
        error = "snapshot unit"
    elif change == "energy":
        reverse.meta["units_lj_energy_j"] *= 2
    elif change == "incomplete":
        del reverse.meta["units_lj_energy_j"]
        error = "incomplete LJ reference"
    else:
        annotate(reverse, "lj", reference=reference if change == "added" else None)

    originals = frame.copy(), reverse.copy()
    records = bidirectional_work(a, a, [(0, frame)], [(0, reverse)], temperature=1)
    assert next(records).work == 0
    with patch.object(atv.Evaluate, "run") as run, patch.object(a, "_cpp") as native:
        with pytest.raises(ValueError, match=error):
            next(records)
        run.assert_not_called()
        native._endpoint_energies.assert_not_called()
    for source, before in zip((frame, reverse), originals, strict=True):
        _assert_unchanged(source, before)


@needs("ATV_BUILD_SEMIEMPIRICAL")
@pytest.mark.parametrize("device", DEVICES)
def test_bidirectional_work_rejects_charge_only_endpoints(device):
    from test_am1bcc_graph import _tetrahedron

    frame = _tetrahedron(6).to_frame()
    annotate(frame, "real")
    frame.meta["energy"] = -99.0
    before = frame["atoms"]["charge"].copy()
    charges = atv.Evaluate(device, units="real").set_evaluator(
        atv.semiempirical.GasteigerCharges(device=device)
    )
    with pytest.raises(ValueError, match="each endpoint must compute potential energy"):
        next(bidirectional_work(charges, charges, [(0, frame)], [], temperature=300))
    assert frame.meta["energy"] == -99.0
    np.testing.assert_array_equal(frame["atoms"]["charge"], before)


def test_bidirectional_work_rejects_nonfinite_energy(frame, endpoint):
    frame["atoms"]["x"][1] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        list(bidirectional_work(endpoint, endpoint, [(1, frame)], [], temperature=300))


@pytest.mark.skipif("cuda" not in HARMONIC_DEVICES, reason="needs CUDA Evaluate and MD")
def test_bidirectional_work_cuda_matches_cpu_on_distinct_snapshots(frame):
    reverse = frame.copy()
    reverse["atoms"]["x"][1] = 31.5  # Minimum-image distance 2.5 across the box.
    reverse.meta["step"] = 18
    forward_samples = [(0, frame)]
    reverse_samples = [(0, reverse)]

    results = {}
    for device in ("cpu", "cuda"):
        a, b = (
            atv.Evaluate(device, units="real").set_evaluator(
                atv.potentials.bond.Harmonic([0.0, k], [0.0, r0])
            )
            for k, r0 in ((0.5, 1.0), (1.0, 0.75))
        )
        results[device] = list(
            bidirectional_work(a, b, forward_samples, reverse_samples, temperature=300)
        )

    assert [r.step for r in results["cpu"]] == [17, 18]
    assert [r.energy_a for r in results["cpu"]] == pytest.approx([0.5, 1.125], rel=1e-9)
    for cpu, cuda in zip(results["cpu"], results["cuda"], strict=True):
        assert (cuda.source, cuda.direction, cuda.step) == (
            cpu.source,
            cpu.direction,
            cpu.step,
        )
        assert (cuda.energy_a, cuda.energy_b, cuda.work) == pytest.approx(
            (cpu.energy_a, cpu.energy_b, cpu.work), rel=1e-9, abs=0
        )


@pytest.mark.parametrize("device", HARMONIC_DEVICES)
def test_bidirectional_work_uses_endpoint_specific_bond_tables(bonded_frame, device):
    bonds = molpy.Block()
    bonds.insert("atomi", np.array([0, 2], dtype=np.uint32))
    bonds.insert("atomj", np.array([1, 3], dtype=np.uint32))
    bonds.insert("type_id", np.array([0, 1], dtype=np.uint32))
    bonded_frame["bonds"] = bonds
    a = atv.Evaluate(device, units="lj").set_evaluator(
        atv.potentials.bond.Harmonic([2.0, 4.0], [0.5, 0.25])
    )
    b = atv.Evaluate(device, units="lj").set_evaluator(
        atv.potentials.bond.Harmonic([3.0, 1.0], [0.0, 0.5])
    )
    samples = [(0, bonded_frame)]
    forward, reverse = bidirectional_work(a, b, samples, samples, temperature=2.0)
    # Both bonds have unit length. Each endpoint has its own K and r0 per type.
    for record in (forward, reverse):
        assert (record.energy_a, record.energy_b) == pytest.approx(
            (2.75, 3.25), rel=1e-9
        )
    assert (forward.work, reverse.work) == pytest.approx((0.25, -0.25), rel=1e-9)


@pytest.mark.parametrize("device", HARMONIC_DEVICES)
def test_bidirectional_work_matches_independent_runs_with_shared_atom(frame, device):
    bonds = molpy.Block()
    for key, values in (("atomi", [0, 1]), ("atomj", [1, 0]), ("type_id", [1, 2])):
        bonds.insert(key, np.array(values, dtype=np.uint32))
    frame["bonds"] = bonds
    endpoints = [
        atv.Evaluate(device, units="real").set_evaluator(
            atv.potentials.bond.Harmonic([0, k, 2], [0, 1, 0.5])
        )
        for k in (1, 3)
    ]
    before = frame.copy()
    expected = []
    for endpoint in endpoints:
        snapshot = frame.copy()
        endpoint.run(snapshot)
        expected.append(snapshot.meta["energy"])
    record = next(bidirectional_work(*endpoints, [(0, frame)], [], temperature=300))
    assert (record.energy_a, record.energy_b) == pytest.approx(expected, rel=1e-9)
    _assert_unchanged(frame, before)


@pytest.mark.parametrize("device", HARMONIC_DEVICES)
def test_bidirectional_work_adds_terms_at_coincidence_and_after_wrap(frame, device):
    a, b = (atv.Evaluate(device, units="real") for _ in range(2))
    for rest in (0.0, 2.0):
        a.set_evaluator(atv.potentials.bond.Harmonic([0, 1], [0, rest]))
    b.set_evaluator(atv.potentials.bond.Harmonic([0, 4], [0, 1]))
    coincident = frame.copy()
    coincident["atoms"]["x"][1] = 2
    wrapped = frame.copy()
    wrapped["atoms"]["x"][1] = 31
    records = list(
        bidirectional_work(
            a, b, [(0, coincident), (1, frame)], [(0, wrapped)], temperature=300
        )
    )
    assert [(r.energy_a, r.energy_b) for r in records] == [(4, 4), (4, 4), (10, 16)]
    assert [r.work for r in records[:2]] == [0, 0]
    assert records[2].work == -6 / records[2].thermal_energy


@pytest.mark.parametrize("device", HARMONIC_DEVICES)
def test_bidirectional_work_rejects_missing_raw_bond_type(frame, device):
    a = atv.Evaluate(device, units="real").set_evaluator(atv.potentials.bond.Harmonic([1], [0]))
    with pytest.raises((ValueError, RuntimeError), match="bond type"):
        next(bidirectional_work(a, a, [(0, frame)], [], temperature=300))


@pytest.mark.parametrize("device", HARMONIC_DEVICES)
def test_bidirectional_work_uses_nearest_cartesian_image(frame, device):
    frame.box = molpy.Box(molpy.core.Cell.matrix([[10, 3, 0], [3, 10, 0], [0, 0, 10]]))
    for axis in ("x", "y"):
        frame["atoms"][axis][:] = [1, 7]
    a, b = (
        atv.Evaluate(device, units="real").set_evaluator(atv.potentials.bond.Harmonic([0, k], [0, 0]))
        for k in (1, 2)
    )
    samples = [(0, frame)]
    forward, reverse = bidirectional_work(a, b, samples, samples, temperature=300)
    # (6, 6, 0) - (10, 3, 0) gives a length of 5 despite fractional
    # coordinates (6/13, 6/13, 0) rounding to zero.
    for record, sign in ((forward, 1), (reverse, -1)):
        assert (record.energy_a, record.energy_b) == pytest.approx((25, 50), rel=1e-9)
        assert record.work == pytest.approx(sign * 41.93496112489714, rel=1e-9)


@pytest.mark.parametrize("device", HARMONIC_DEVICES)
def test_bidirectional_work_refreshes_cell_and_validates_later_geometry(frame, device):
    endpoint = atv.Evaluate(device, units="real").set_evaluator(
        atv.potentials.bond.Harmonic([0, 1], [0, 0])
    )
    smaller = frame.copy()
    smaller.box = molpy.Box.cube(3.0)
    invalid = smaller.copy()
    invalid["atoms"].insert("unknown", np.ones(2))
    records = bidirectional_work(
        endpoint, endpoint, [(0, frame)], [(1, smaller), (2, invalid)], temperature=300
    )
    assert next(records).energy_a == 4
    assert next(records).energy_a == 1
    with pytest.raises(RuntimeError, match="unsupported column"):
        next(records)


@pytest.mark.parametrize("device", HARMONIC_DEVICES)
def test_bidirectional_work_rechecks_cached_pair_and_topology(frame, device):
    a, b = [
        atv.Evaluate(device, units="real").set_evaluator(atv.potentials.bond.Harmonic([0, k], [0, 0]))
        for k in (1, 2)
    ]
    assert (
        next(bidirectional_work(a, a, [(0, frame)], [], temperature=300)).energy_b == 4
    )
    assert (
        next(bidirectional_work(a, b, [(0, frame)], [], temperature=300)).energy_b == 8
    )
    changed = frame.copy()
    changed["bonds"]["type_id"][:] = 0
    assert (
        next(bidirectional_work(a, b, [(0, changed)], [], temperature=300)).energy_b
        == 0
    )
