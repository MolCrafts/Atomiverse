"""Public band construction, endpoint correspondence and budget exits."""

import molpy
import numpy as np
import pytest

from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_PATH")

from atomiverse import BondHarmonic
from atomiverse.path import NEB


def endpoint(x=2.5, tags=(41, 7), reverse=False, kind=0):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    atoms.insert("tag", np.array(tags, dtype=np.int32))
    atoms.insert("x", np.array([x, 0.0] if reverse else [0.0, x]))
    for key in ("y", "z"):
        atoms.insert(key, np.zeros(2))
    atoms.insert("mass", np.ones(2))
    atoms.insert("type_id", np.ones(2, dtype=np.uint32))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    for key, value in (
        ("atomi", int(reverse)),
        ("atomj", int(not reverse)),
        ("type_id", kind),
    ):
        bonds.insert(key, np.array([value], dtype=np.uint32))
    frame["bonds"] = bonds
    return frame


def test_run_retains_evaluator_aligns_tags_and_reports_evaluated_image():
    start = endpoint(1.0)
    end = endpoint(tags=(7, 41), reverse=True)
    band = NEB(end, 3, 2.0)
    band.set_evaluator(BondHarmonic([1.0], [1.0]))
    assert band.run(start, 1) == band.iterations == 1
    assert not band.converged and band.climbing_image == -1
    middle = band.images[1]
    assert middle.meta["energy"] == pytest.approx(0.75**2)
    np.testing.assert_allclose(middle["atoms"]["x"], [0.0, 1.75])
    np.testing.assert_allclose(middle["atoms"]["fx"], [1.5, 0.0], atol=1e-14)
    np.testing.assert_array_equal(band.images[-1]["atoms"]["tag"], [41, 7])
    np.testing.assert_array_equal(start["atoms"]["x"], [0.0, 1.0])
    np.testing.assert_array_equal(end["atoms"]["x"], [2.5, 0.0])


@pytest.mark.parametrize("spacing", [1e-3, 1e-5])
def test_run_converges_at_harmonic_minimum_on_short_band(spacing):
    band = NEB(endpoint(1.0 + spacing), 3, 2.0, climb_after=0)
    band.set_evaluator(BondHarmonic([1.0], [1.0]))
    assert band.run(endpoint(1.0 - spacing), 1) == 1
    assert band.converged


@pytest.mark.parametrize(
    "kwargs",
    [{"ftol": float("nan")}, {"memory": 0}, {"max_step": 0}, {"climb_after": -1}],
)
def test_constructor_rejects_invalid_options(kwargs):
    with pytest.raises(ValueError):
        NEB(endpoint(), 3, 1.0, **kwargs)


def test_run_rejects_invalid_inputs():
    band = NEB(endpoint(), 3, 1.0)
    with pytest.raises(TypeError):
        band.set_evaluator(object())
    with pytest.raises(ValueError):
        band.run(endpoint(1.0), 1)
    band.set_evaluator(BondHarmonic([1.0], [1.0]))
    with pytest.raises(ValueError):
        band.run(endpoint(1.0), 0)
    with pytest.raises(ValueError, match="tags"):
        band.run(endpoint(tags=(41, 8)), 1)
    with pytest.raises(RuntimeError, match="duplicate"):
        band.run(endpoint(tags=(41, 41)), 1)
    with pytest.raises(ValueError, match="bonds"):
        band.run(endpoint(kind=1), 1)
    with pytest.raises(ValueError, match="tangent"):
        band.run(endpoint(), 1)
    band.set_evaluator(BondHarmonic([], []))
    with pytest.raises(ValueError, match="bond type"):
        band.run(endpoint(1.0), 1)
    for field in ("units", "boxes", "identities"):
        start = endpoint(1.0)
        if field == "units":
            start.meta["units_style"] = "real"
        elif field == "boxes":
            start.box = molpy.Box.cube(22.0)
        else:
            start["atoms"].insert("atomic_number", np.ones(2, dtype=np.uint32))
        with pytest.raises(ValueError, match=field):
            band.run(start, 1)
