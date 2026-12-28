"""Fixed-geometry QEq at the molpy Frame boundary."""

import molpy
import numpy as np
import pytest

from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

import atomiverse as atv
from atomiverse._binding import _cpp


@pytest.fixture(params=["cpu", "cuda"] if hasattr(_cpp, "_CudaQEq") else ["cpu"])
def device(request):
    return request.param


def _pair(types=True, x=1.0):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    atoms.insert("x", np.array([x, x + 2.0]))
    atoms.insert("y", np.zeros(2))
    atoms.insert("z", np.zeros(2))
    atoms.insert("atomic_number", np.array([6, 6], dtype=np.uint64))
    if types:
        atoms.insert("type_id", np.array([2, 1], dtype=np.uint64))
    frame["atoms"] = atoms
    return frame


def test_evaluate_replaces_charge_at_fixed_total(device):
    frame = _pair()
    frame["atoms"].insert("charge", np.array([0.25, 0.0]))
    keys = set(frame["atoms"].keys())
    k = 14.399645478487882
    model = atv.md.QEq(2.0, 0.25, device=device)
    model.set_type(1, 4 * k, 12 * k).set_type(2, 7 * k, 14 * k)
    evaluation = atv.Evaluate(device=device, units="metal").set_evaluator(model)
    evaluation.run(frame)
    assert set(frame["atoms"].keys()) == keys
    np.testing.assert_allclose(frame["atoms"]["charge"], [-0.005, 0.255], atol=1e-12, rtol=0)
    assert model.net_charge == pytest.approx(0.25, abs=1e-12)
    assert model.qeq_energy == pytest.approx(k * 4399 / 3200, rel=1e-12)
    with pytest.raises(ValueError, match="separate Evaluate pass"):
        evaluation.set_evaluator(model)


def test_run_publishes_only_charge_in_original_row_order(device):
    frame = _pair()
    keys = set(frame["atoms"].keys())
    k = 14.399645478487882
    model = atv.md.QEq(cutoff=2.0, qtot=0.25, device=device)
    assert model.set_type(1, 4 * k, 12 * k).set_type(2, 7 * k, 14 * k) is model
    model.run(frame, units="metal")
    assert model.charges == pytest.approx([-0.005, 0.255], abs=1e-12)
    assert model.net_charge == pytest.approx(0.25, abs=1e-12)
    assert model.qeq_energy == pytest.approx(k * 4399 / 3200, rel=1e-12)
    assert set(frame["atoms"].keys()) == keys | {"charge"}
    np.testing.assert_allclose(frame["atoms"]["charge"], model.charges, rtol=1e-12)
    np.testing.assert_array_equal(frame["atoms"]["x"], [1.0, 3.0])

    # Solve in SI and restore the Frame's charge unit (e).
    e = 1.602176634e-19
    si = (
        atv.md.QEq(3.0e-10, device=device)
        .set_type(1, 4 * k, 12 * k / e)
        .set_type(2, 7 * k, 14 * k / e)
    )
    si.run(frame, units="si")
    np.testing.assert_allclose(
        si.charges, np.array([-0.12, 0.12]) * e, rtol=1e-12, atol=0
    )
    np.testing.assert_allclose(frame["atoms"]["charge"], [-0.12, 0.12], rtol=1e-12)
    assert frame.meta["units_style"] == "metal"


@pytest.mark.parametrize("x", range(6))
def test_run_includes_translated_cutoff_pair_in_si(device, x):
    frame = _pair(x=x)
    e = 1.602176634e-19
    model = (
        atv.md.QEq(2e-10, device=device).set_type(2, 50, 120 / e).set_type(1, 70, 140 / e)
    )
    model.run(frame, units="si")
    # Neutral pair at 2 Å, q = (chi2 - chi1) / (eta1 + eta2 - 2 k / r).
    q = 20 / (260 - 14.399645478487882)
    np.testing.assert_allclose(np.asarray(model.charges) / e, [q, -q], rtol=1e-12)
    np.testing.assert_allclose(frame["atoms"]["charge"], [q, -q], rtol=1e-12)


def test_run_requires_registered_force_field_types(device):
    model = atv.md.QEq(2.0, device=device).set_type(1, 4.0, 12.0)
    with pytest.raises(RuntimeError, match="type_id"):
        model.run(_pair(types=False), units="metal")
    frame = _pair()
    with pytest.raises(RuntimeError, match="atom type 2"):
        model.run(frame, units="metal")
    assert "charge" not in frame["atoms"].keys()


def test_run_refreshes_periodic_geometry_and_preserves_charge_on_failure(device):
    frame = _pair()
    frame.box = molpy.Box.cube(10.0)
    model = atv.md.QEq(2.0, device=device).set_type(1, 4, 12).set_type(2, 7, 14)
    frame.meta["units_style"] = "lj"
    for distance, expected in [(8, 3 / 25), (7, 3 / 26)]:
        frame["atoms"].insert("x", np.array([1.0, 1.0 + distance]))
        model.run(frame, units="lj")
        np.testing.assert_allclose(
            frame["atoms"]["charge"], [-expected, expected], rtol=1e-12
        )
        assert tuple(model.pcg_iterations) == (0, 0)

    before = np.array(frame["atoms"]["charge"], copy=True)
    frame["atoms"].insert("x", np.ones(2))
    with pytest.raises(RuntimeError, match="coincident"):
        model.run(frame, units="lj")
    np.testing.assert_array_equal(frame["atoms"]["charge"], before)


def test_run_clears_previous_population_on_empty_neutral_frame(device):
    model = atv.md.QEq(2.0, device=device).set_type(1, 4, 12).set_type(2, 7, 14)
    model.run(_pair(), units="metal")
    empty = molpy.Frame()
    empty.meta["units_style"] = "metal"
    atoms = molpy.Block()
    for axis in "xyz":
        atoms.insert(axis, np.empty(0))
    atoms.insert("type_id", np.empty(0, dtype=np.uint64))
    empty["atoms"] = atoms
    model.run(empty, units="metal")
    assert len(model.charges) == len(empty["atoms"]["charge"]) == 0
    assert model.net_charge == model.qeq_energy == 0
    with pytest.raises(ValueError, match="nonzero target"):
        atv.md.QEq(2, 0.25, device=device).run(empty, units="metal")
