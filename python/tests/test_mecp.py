"""Public minimum-energy crossing evaluator and result contracts."""

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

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


def make_search(a=flat, b=flat, *args):
    method = MECP(*args)
    method.surface_a.set_evaluator(a)
    method.surface_b.set_evaluator(b)
    return method


def test_run_retains_functions_and_publishes_mean_once(frame):
    assert atv.path.MECP is MECP
    snapshots = []

    class Tilt:
        def __call__(self, point):
            snapshots.append(point)
            flat(point)
            point.meta["energy"] = 1.0
            point["atoms"]["fx"] = np.array([2.0])

    search = make_search(Tilt())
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
def test_run_requires_fresh_outputs_even_for_evaluated_input(frame, missing):
    def incomplete(point):
        if missing != "energy":
            point.meta["energy"] = 0.0
        for key in ("fx", "fy", "fz"):
            if key != missing:
                point["atoms"][key] = np.zeros(1)

    search = make_search(b=incomplete)
    with pytest.raises((ValueError, RuntimeError), match="finite"):
        search.run(frame, 0)


@pytest.mark.parametrize("mask", [np.int32(1), np.int32(2), np.float64(0)])
def test_run_rejects_invalid_or_all_fixed_masks(frame, mask):
    frame["atoms"].insert("fixed", np.array([mask]))
    with pytest.raises((ValueError, RuntimeError)):
        make_search().run(frame, 0)


@pytest.mark.parametrize("key", ["tag", "x", "units_style"])
def test_run_rejects_changed_surface_input(frame, key):
    def changed(point):
        flat(point)
        if key == "units_style":
            point.meta[key] = "real"
        elif key == "tag":
            point["atoms"][key] = np.array([8], dtype=np.int32)
        else:
            point["atoms"][key] = np.ones(1)

    with pytest.raises(ValueError, match=r"changed|moved"):
        make_search(changed).run(frame, 0)
    assert frame.meta["energy"] == 25


def test_run_propagates_exception_and_invalidates_old_result(frame):
    fail = False

    def surface(point):
        if fail:
            raise LookupError("surface failed")
        flat(point)

    search = make_search(b=surface)
    search.run(frame, 0)
    assert search.stop_reason == "singular"
    fail = True
    with pytest.raises(LookupError, match="surface failed"):
        search.run(frame, 1)
    with pytest.raises(RuntimeError, match="run first"):
        _ = search.energy_a
    fail = False
    assert search.run(frame, 0) == 0


def test_run_requires_an_evaluator_on_both_surfaces(frame):
    search = MECP()
    search.surface_a.set_evaluator(flat)
    with pytest.raises(RuntimeError, match="force source"):
        search.run(frame, 0)


@needs("ATV_BUILD_POTENTIALS")
def test_run_finds_the_crossing_of_two_harmonic_bonds():
    """Stiffnesses k and lengths a, b cross at the midpoint when both k are equal."""
    from atomiverse.potentials.bond import Harmonic

    dimer = molpy.Frame()
    dimer.meta["units_style"] = "metal"
    dimer.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    atoms.insert("tag", np.array([1, 2], dtype=np.int32))
    for key, values in {"x": [0.0, 1.1], "y": [0.0, 0.0], "z": [0.0, 0.0]}.items():
        atoms.insert(key, np.array(values))
    dimer["atoms"] = atoms
    bonds = molpy.Block()
    for key, value in {"atomi": 0, "atomj": 1, "type_id": 0}.items():
        bonds.insert(key, np.array([value], dtype=np.uint32))
    dimer["bonds"] = bonds
    search = MECP(1e-10, 1e-8)
    search.surface_a.set_evaluator(Harmonic([3.0], [1.0]))
    search.surface_b.set_evaluator(Harmonic([3.0], [1.4]))
    search.run(dimer, 50)
    assert search.converged
    x = dimer["atoms"]["x"]
    assert x[1] - x[0] == pytest.approx(1.2, abs=1e-8)
    assert search.energy_a == pytest.approx(search.energy_b, abs=1e-10)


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
    method.surface_a.set_evaluator(surface)
    del surface, method
    gc.collect()
    assert reference() is None


@pytest.mark.parametrize("scale", [1.0, 1e-16])
def test_run_resolves_crossing_after_energy_rescaling(frame, scale):
    def surface(point, center):
        x, y, z = (point["atoms"][axis][0] for axis in "xyz")
        point.meta["energy"] = float(scale * ((x - center) ** 2 + y * y + z * z))
        for axis, u in zip("xyz", (x - center, y, z), strict=True):
            point["atoms"]["f" + axis] = np.array([-2 * scale * u])

    search = make_search(lambda p: surface(p, 0.0), lambda p: surface(p, 1.0), scale * 1e-10, scale * 1e-10, 1.0)
    assert search.run(frame, 5) == 1
    assert search.stop_reason == "converged"
    assert frame["atoms"]["x"][0] == 0.5
    assert search.gap == 0.0


def test_run_rejects_unknown_constraint_tag(frame):
    block = molpy.Block()
    for key, value in {"tag": 8, "fixed_x": 0, "fixed_y": 1, "fixed_z": 0}.items():
        block.insert(key, np.array([value], dtype=np.int32))
    frame["fixed_axes"] = block
    with pytest.raises(ValueError, match="unique fixed_axes tags"):
        make_search().run(frame, 0)


def test_run_publishes_last_accepted_point_before_trial_exception(frame):
    def linear(point):
        x = point["atoms"]["x"][0]
        if x > 0.3:
            raise LookupError("invalid trial")
        flat(point)
        point.meta["energy"] = float(x - 1)
        point["atoms"]["fx"] = np.array([-1.0])

    search = make_search(linear)
    with pytest.raises(LookupError, match="invalid trial"):
        search.run(frame, 5)
    assert search.stop_reason == "trial_error"
    assert search.energy_a == search.gap == -0.8
    assert search.energy_b == search.projected_force_norm == 0
    assert frame["atoms"]["x"][0] == 0.2
    assert frame["atoms"]["fx"][0] == -0.5
    assert frame.meta["energy"] == -0.4


def test_run_hands_a_private_copy_to_every_call(frame):
    seen = []

    def linear(point):
        seen.append(point)
        atoms = point["atoms"]
        assert np.isnan(point.meta["energy"])
        assert np.isnan(atoms["fx"][0])
        point.meta["energy"] = float(atoms["x"][0] - 1)
        atoms["fx"][:] = -1.0
        atoms["fy"][:] = 0.0
        atoms["fz"][:] = 0.0

    assert make_search(linear).run(frame, 2) == 2
    assert len(seen) == 3
    assert len(set(map(id, [frame, *seen]))) == 4
    assert [point["atoms"]["x"][0] for point in seen] == pytest.approx([0, 0.2, 0.4])
