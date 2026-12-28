"""Public minimum-energy crossing callback and result contracts."""

import molpy
import numpy as np
import pytest

from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_PATH")

import atomiverse as atv
from atomiverse.path import MECP


@pytest.fixture
def frame():
    f = molpy.Frame()
    f.meta["units_style"] = "metal"
    f.meta["energy"] = 25.0
    f.box = molpy.Box.cube(10.0)
    atoms = molpy.Block()
    atoms.insert("tag", np.array([7], dtype=np.int32))
    for key in ("x", "y", "z", "fx", "fy", "fz"):
        atoms.insert(key, np.zeros(1))
    f["atoms"] = atoms
    return f


def flat(f):
    f.meta["energy"] = 0.0
    for axis in "xyz":
        f["atoms"]["f" + axis] = np.zeros(1)


@pytest.fixture
def search():
    method = MECP()
    method.set_surface_a(flat)
    method.set_surface_b(flat)
    return method


def test_run_retains_callbacks_and_publishes_mean_once(frame, search):
    assert atv.path.MECP is MECP
    snapshots = []

    class Tilt:
        def __call__(self, point):
            snapshots.append(point)
            flat(point)
            point.meta["energy"] = 1.0
            point["atoms"]["fx"] = np.array([2.0])

    search.set_surface_a(Tilt())
    assert search.run(frame, 0) == 0
    assert search.gap == search.energy_a == 1
    assert search.energy_b == search.projected_force_norm == 0
    assert search.stop_reason == "max_iter"
    assert not search.converged
    assert len(snapshots) == 1 and snapshots[0].meta["energy"] == 1
    assert frame.meta["energy"] == 0.5
    np.testing.assert_array_equal(frame["atoms"]["fx"], [1.0])
    with pytest.raises(AttributeError):
        search.gap = 0


@pytest.mark.parametrize("missing", ["energy", "fy"])
def test_run_requires_fresh_outputs_even_for_evaluated_input(frame, search, missing):
    def incomplete(point):
        if missing != "energy":
            point.meta["energy"] = 0.0
        for key in ("fx", "fy", "fz"):
            if key != missing:
                point["atoms"][key] = np.zeros(1)

    search.set_surface_b(incomplete)
    with pytest.raises((ValueError, RuntimeError), match="finite"):
        search.run(frame, 0)


@pytest.mark.parametrize("mask", [np.int32(1), np.int32(2), np.float64(0)])
def test_run_rejects_invalid_or_all_fixed_masks(frame, search, mask):
    frame["atoms"].insert("fixed", np.array([mask]))
    with pytest.raises((ValueError, RuntimeError)):
        search.run(frame, 0)


@pytest.mark.parametrize("key", ["tag", "x", "units_style"])
def test_run_rejects_changed_surface_input(frame, search, key):
    def changed(point):
        flat(point)
        if key == "units_style":
            point.meta[key] = "real"
        elif key == "tag":
            point["atoms"][key] = np.array([8], dtype=np.int32)
        else:
            point["atoms"][key] = np.ones(1)

    search.set_surface_a(changed)
    with pytest.raises(ValueError, match="changed"):
        search.run(frame, 0)
    assert frame.meta["energy"] == 25


def test_run_propagates_exception_and_invalidates_old_result(frame, search):
    def failed(_):
        raise LookupError("surface failed")

    search.run(frame, 0)
    assert search.stop_reason == "singular"
    search.set_surface_b(failed)
    with pytest.raises(LookupError, match="surface failed"):
        search.run(frame, 1)
    with pytest.raises(RuntimeError, match="run first"):
        _ = search.energy_a
    search.set_surface_b(flat)
    assert search.run(frame, 0) == 0


def test_callback_cycle_is_collectible():
    import gc
    import weakref

    class Surface:
        def __call__(self, point):
            flat(point)

    method = MECP()
    surface = Surface()
    surface.search = method
    reference = weakref.ref(surface)
    method.set_surface_a(surface)
    del surface, method
    gc.collect()
    assert reference() is None


@pytest.mark.parametrize("scale", [1.0, 1e-16])
def test_run_resolves_crossing_after_energy_rescaling(frame, scale):
    def surface(point, center):
        x, y, z = (point["atoms"][axis][0] for axis in "xyz")
        point.meta["energy"] = float(scale * ((x - center) ** 2 + y * y + z * z))
        for axis, u in zip("xyz", (x - center, y, z)):
            point["atoms"]["f" + axis] = np.array([-2 * scale * u])

    search = MECP(scale * 1e-10, scale * 1e-10, 1.0)
    search.set_surface_a(lambda p: surface(p, 0.0))
    search.set_surface_b(lambda p: surface(p, 1.0))
    assert search.run(frame, 5) == 1
    assert search.stop_reason == "converged"
    assert frame["atoms"]["x"][0] == 0.5
    assert search.gap == 0.0


def test_run_rejects_unknown_constraint_tag(frame, search):
    block = molpy.Block()
    for key, value in dict(tag=8, fixed_x=0, fixed_y=1, fixed_z=0).items():
        block.insert(key, np.array([value], dtype=np.int32))
    frame["fixed_axes"] = block
    with pytest.raises(ValueError, match="unique fixed_axes tags"):
        search.run(frame, 0)


def test_run_publishes_last_accepted_point_before_trial_exception(frame, search):
    def linear(point):
        x = point["atoms"]["x"][0]
        if x > 0.3:
            raise LookupError("invalid trial")
        flat(point)
        point.meta["energy"] = float(x - 1)
        point["atoms"]["fx"] = np.array([-1.0])

    search.set_surface_a(linear)
    with pytest.raises(LookupError, match="invalid trial"):
        search.run(frame, 5)
    assert search.stop_reason == "trial_error"
    assert search.energy_a == search.gap == -0.8
    assert search.energy_b == search.projected_force_norm == 0
    assert frame["atoms"]["x"][0] == 0.2
    assert frame["atoms"]["fx"][0] == -0.5
    assert frame.meta["energy"] == -0.4


def test_run_reuses_separate_surface_frames(frame, search):
    a, b = [], []
    storage = []

    def linear(point):
        a.append(point)
        atoms = point["atoms"]
        storage.append(
            tuple(atoms[k].ctypes.data for k in ("x", "y", "z", "fx", "fy", "fz"))
        )
        assert np.isnan(point.meta["energy"])
        assert np.isnan(point["atoms"]["fx"][0])
        point.meta["energy"] = float(atoms["x"][0] - 1)
        atoms["fx"][:] = -1.0
        atoms["fy"][:] = 0.0
        atoms["fz"][:] = 0.0

    def other(point):
        b.append(point)
        flat(point)

    search.set_surface_a(linear)
    search.set_surface_b(other)
    assert search.run(frame, 2) == 2
    assert len(a) == len(b) == 3
    assert len(set(storage)) == 1
    assert a[0] is not b[0]
    for trials in (a, b):
        assert trials[0] is not frame
        assert all(point is trials[0] for point in trials)
