"""Frame boundary and zero-move certification for eigenvector following."""

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_PATH")

from atomiverse.path import EigenvectorFollowing


def geometry():
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    atoms.insert("tag", np.array([7, 2], dtype=np.int32))
    atoms.insert("fixed", np.array([1, 0], dtype=np.int32))
    for key in "xyz":
        atoms.insert(key, np.array([1.0, 0.0]))
    frame["atoms"] = atoms
    return frame


def freeze(frame, tags, y):
    mask = molpy.Block()
    for key in ("tag", "fixed_x", "fixed_y", "fixed_z"):
        values = tags if key == "tag" else [y if key == "fixed_y" else 0] * len(tags)
        mask.insert(key, np.array(values, dtype=np.int32))
    frame["fixed_axes"] = mask


def test_run_reuses_callback_columns_across_probes():
    frame = geometry()
    for key in ("type_id", "atomic_number"):
        frame["atoms"].insert(key, np.array([1, 2], dtype=np.uint64))
    columns = {}

    def force(image):
        atoms = image["atoms"]
        for key in ("x", "y", "z", "fx", "fy", "fz"):
            view = atoms[key]
            assert np.shares_memory(view, columns.setdefault(key, view))
        image.meta["energy"] = 0.0
        for key in "xyz":
            out = atoms["f" + key]
            assert np.isnan(out).all()
            np.multiply(atoms[key], 2 if key == "x" else -2, out=out)

    method = EigenvectorFollowing()
    method.set_force_fn(force)
    method.run(frame, 0)
    assert method.converged


def test_run_projects_both_masks_and_exports_reactions():
    frame = geometry()
    freeze(frame, [2], 1)

    images = []

    def force(image):
        images.append(image)
        assert image is not frame
        assert "stress" not in image.meta
        assert np.isnan(image.meta["energy"])
        atoms = image["atoms"]
        for key in ("fx", "fy", "fz"):
            assert np.isnan(atoms[key]).all()
        image.meta["energy"] = 2.0
        image.meta["stress"] = [1.0] * 6
        for key in "xyz":
            assert atoms[key][0] == 1
            atoms["f" + key] = (2 if key == "x" else -2) * atoms[key]
        assert atoms["y"][1] == 0
        atoms["fy"] = np.array([-2.0, 7.0])

    method = EigenvectorFollowing()
    method.set_force_fn(force)
    assert method.run(frame, 0) == 0
    assert len(images) > 1 and all(image is images[0] for image in images)
    assert method.converged
    assert method.spectrum == pytest.approx([-2, 2])
    np.testing.assert_array_equal(frame["atoms"]["fy"], [-2, 7])
    np.testing.assert_array_equal(frame["atoms"]["fixed"], [1, 0])
    np.testing.assert_array_equal(frame.meta["stress"], [1.0] * 6)


@pytest.mark.parametrize("tags,y", [([8], 1), ([2, 2], 0), ([2], 2)])
def test_run_rejects_invalid_axis_masks(tags, y):
    frame = geometry()
    freeze(frame, tags, y)
    method = EigenvectorFollowing()
    method.set_force_fn(lambda image: pytest.fail("invalid mask reached evaluator"))
    with pytest.raises(ValueError, match="fixed_axes"):
        method.run(frame, 0)


@pytest.mark.parametrize("fault", ["energy", "fz", "tag", "x", "atomic_number"])
def test_run_isolates_callback_and_requires_fresh_outputs(fault):
    frame = geometry()
    frame["atoms"].insert("atomic_number", np.array([1, 2], dtype=np.uint64))
    frame.meta["energy"] = 1.0
    for key in ("fx", "fy", "fz"):
        frame["atoms"][key] = np.ones(2)

    def bad(image):
        if fault != "energy":
            image.meta["energy"] = 2.0
        for key in ("fx", "fy", "fz"):
            if key != fault:
                image["atoms"][key] = np.zeros(2)
        if fault in ("tag", "x", "atomic_number"):
            image["atoms"][fault] = image["atoms"][fault][::-1].copy()

    method = EigenvectorFollowing()
    method.set_force_fn(bad)
    with pytest.raises(ValueError, match=r"finite energy|finite forces|atom identities|moved atoms"):
        method.run(frame, 0)
    assert frame.meta["energy"] == 1
    np.testing.assert_array_equal(frame["atoms"]["x"], [1, 0])
    np.testing.assert_array_equal(frame["atoms"]["tag"], [7, 2])


def test_set_force_fn_allows_callback_cycle_collection():
    import gc
    import weakref

    class Evaluator:
        def __call__(self, image):
            raise AssertionError("not running a search")

    callback = Evaluator()
    callback.search = EigenvectorFollowing()
    callback.search.set_force_fn(callback)
    ref = weakref.ref(callback)
    del callback
    gc.collect()
    assert ref() is None


def test_curvature_uses_stored_probe_distances():
    frame = geometry()
    origin = 2.0**40
    frame["atoms"]["x"] = np.array([1.0, origin])

    def force(image):
        atoms = image["atoms"]
        x = atoms["x"][1] - origin
        image.meta["energy"] = x**4 - x**2
        atoms["fx"] = np.array([0.0, 2 * x - 4 * x**3])
        for key in ("fy", "fz"):
            atoms[key] = np.zeros(2)

    # Rounding at the binade boundary gives unequal left and right distances.
    method = EigenvectorFollowing(displacement=0.00125)
    method.set_force_fn(force)
    method.run(frame, 0)
    assert method.curvature == pytest.approx(-2, abs=1e-12)


@needs("ATV_BUILD_MINIMIZER")
@pytest.mark.parametrize("optimizer_first", [True, False])
def test_minimize_rejects_saddle_after_fixed_cg(optimizer_first):
    from atomiverse.minimizer import CG, LBFGS, Minimize
    from atomiverse.path import SaddleConverged

    driver = Minimize(units="metal").set_optimizer(CG(fixed_fletcher_reeves=True))
    search = EigenvectorFollowing()
    mount, part = (driver.set_optimizer, search) if optimizer_first else (driver.add_criterion, SaddleConverged(search))
    with pytest.raises(ValueError, match="EigenvectorFollowing"):
        mount(part)
    with pytest.raises(ValueError, match="set_optimizer already configured"):
        driver.set_optimizer(LBFGS())


@needs("ATV_BUILD_MINIMIZER")
def test_minimize_certifies_only_the_followed_saddle():
    from atomiverse.minimizer import Minimize, MinimizeResult
    from atomiverse.path import SaddleConverged

    frame = geometry()
    search = EigenvectorFollowing()
    driver = Minimize(units="metal").set_optimizer(search)
    with pytest.raises(ValueError, match="SaddleConverged"):
        driver.run(frame, 0)
    driver.add_criterion(SaddleConverged(search))

    def quadratic(image):
        atoms = image["atoms"]
        image.meta["energy"] = 0.0
        for key in "xyz":
            atoms["f" + key] = (sign if key == "x" else -2) * atoms[key]

    search.set_force_fn(quadratic)
    for sign in (-2, 2):
        result = driver.run(frame, 0)
        assert isinstance(result, MinimizeResult)
        assert result.iterations == 0
        assert result.converged == search.converged == (sign == 2)
        assert result.stop_reason == ("index_one_saddle" if sign == 2 else "")


@needs("ATV_BUILD_MINIMIZER")
def test_minimize_releases_callback_capturing_driver():
    import gc
    import weakref

    from atomiverse.minimizer import Minimize
    from atomiverse.path import SaddleConverged

    def configure():
        search = EigenvectorFollowing()
        driver = Minimize(SaddleConverged(search)).set_optimizer(search)
        search.set_force_fn(lambda image: driver.units_style)
        return weakref.ref(driver)

    reference = configure()
    gc.collect()
    assert reference() is None
