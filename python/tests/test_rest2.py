"""Replay REST2 on borrowed, independently ordered Frames."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD", "ATV_BUILD_PATH")

from atomiverse.path import Rest2


def replica(r, mask=(1, 0)):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    atoms.insert("tag", np.array([7, 2], np.int32))
    atoms.insert("solute", np.array(mask, np.uint64))
    atoms.insert("x", np.array([0.0, r]))
    for key in "yz":
        atoms.insert(key, np.zeros(2))
    for key in ("mass", "charge"):
        atoms.insert(key, np.ones(2))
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
