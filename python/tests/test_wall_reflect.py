"""Public fixed-face registration and drift semantics."""

import gc

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

from atomiverse.md import MD, FixEfield, FixWallReflect


def test_constructor_rejects_nonfinite_plane():
    with pytest.raises(ValueError, match="wall_pos"):
        FixWallReflect(axis=1, side=-1, wall_pos=np.nan)


def test_set_observer_rejects_nonlocal_device():
    driver = MD(units="lj")
    driver.device = "cuda"  # Exercise dispatch without constructing a GPU driver.
    with pytest.raises(ValueError, match="local CPU"):
        driver.set_observer(FixWallReflect(0, 1, 1))


def test_run_keeps_temporary_face_across_exact_contact():
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for key, value in zip(
        ("x", "y", "z", "vx", "vy", "vz", "mass"),
        (0.75, 0, 0, 1, 0.5, 0, 1),
        strict=True,
    ):
        atoms.insert(key, np.array([value], dtype=float))
    atoms.insert("type_id", np.ones(1, dtype=np.uint32))
    atoms.insert("charge", np.zeros(1))
    frame["atoms"] = atoms
    driver = MD(dt=0.25, units="lj")
    driver.set_evaluator(FixEfield(0, 0, 0))
    driver.set_observer(FixWallReflect(axis=0, side=1, wall_pos=1))
    gc.collect()
    for steps, x, vx, y in [(0, 0.75, 1, 0), (1, 1, 1, 0.125), (1, 0.75, -1, 0.25)]:
        driver.run(frame, steps)
        assert [frame["atoms"][k][0] for k in ("x", "vx", "y", "vy")] == [x, vx, y, 0.5]
