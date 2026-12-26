"""Fixed-geometry QEq at the molpy Frame boundary."""

import molpy
import numpy as np
import pytest

from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

import atomiverse as av


def _pair(types=True):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    atoms.insert("x", np.array([1.0, 3.0]))
    atoms.insert("y", np.zeros(2))
    atoms.insert("z", np.zeros(2))
    atoms.insert("atomic_number", np.array([6, 6], dtype=np.uint64))
    if types:
        atoms.insert("type_id", np.array([2, 1], dtype=np.uint64))
    frame["atoms"] = atoms
    return frame


def test_run_publishes_only_charge_in_original_row_order():
    frame = _pair()
    keys = set(frame["atoms"].keys())
    k = 14.399645478487882
    model = av.QEq(cutoff=2.0, qtot=0.25)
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
    si = av.QEq(3.0e-10).set_type(1, 4 * k, 12 * k / e).set_type(2, 7 * k, 14 * k / e)
    si.run(frame, units="si")
    np.testing.assert_allclose(
        si.charges, np.array([-0.12, 0.12]) * e, rtol=1e-12, atol=0
    )
    np.testing.assert_allclose(frame["atoms"]["charge"], [-0.12, 0.12], rtol=1e-12)
    assert frame.meta["units_style"] == "metal"


def test_run_requires_registered_force_field_types():
    model = av.QEq(2.0).set_type(1, 4.0, 12.0)
    with pytest.raises(RuntimeError, match="type_id"):
        model.run(_pair(types=False), units="metal")
    frame = _pair()
    with pytest.raises(RuntimeError, match="atom type 2"):
        model.run(frame, units="metal")
    assert "charge" not in frame["atoms"].keys()
