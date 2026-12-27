"""Borrowed CUDA solvents on the public single-point driver."""

import gc
import math

import numpy as np
import pytest
from _domains import skip_module_unless

import atomiverse as av
from atomiverse._binding import _cpp

skip_module_unless("ATV_BUILD_POTENTIALS")
if not (hasattr(_cpp, "_CudaGbObc1") and hasattr(_cpp, "_CudaGbObc2")):
    pytest.skip("requires CUDA OBC solvents with Evaluate", allow_module_level=True)

from atomiverse.potentials import cuda
from gb_obc_helpers import _frame


needs_neighbor = pytest.mark.skipif(
    not hasattr(_cpp._CudaEvaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR"
)


@pytest.fixture(params=[cuda.GbObc1, cuda.GbObc2])
def model(request):
    return request.param


def test_set_evaluator_retains_temporary_and_uses_default_gamma(model):
    assert model.Mode is av.GbObc2.Mode
    driver = av.Evaluate(device="cuda", units="real").set_evaluator(model([1.5], [0.8]))
    gc.collect()
    frame = _frame()
    driver.run(frame)
    gamma = 28.3919551 / (4 * math.pi) if model is cuda.GbObc1 else 2.25936
    explicit = model([1.5], [0.8], gamma=gamma)
    av.single_point(_frame(), explicit, device="cuda")
    assert frame.meta["energy"] == pytest.approx(
        explicit.polar_energy + explicit.ace_energy, rel=1e-13
    )
    with pytest.raises(ValueError, match="same device"):
        av.Evaluate().set_evaluator(explicit)


@pytest.mark.parametrize("missing", ["charge", "type_id"])
def test_run_requires_fields(model, missing):
    with pytest.raises(RuntimeError, match=missing):
        av.single_point(_frame(missing=missing), model([1.5], [0.8]), device="cuda")


@needs_neighbor
def test_run_boundary_and_snapshots(model):
    first = model is cuda.GbObc1
    gb = model([1.5], [0.8], model.Mode.CutoffNonPeriodic, 5)
    driver = av.Evaluate(device="cuda", units="real").set_evaluator(gb)
    driver.set_neighbor(av.NeighborList(5, 0 if first else 0.5))
    driver.run(_frame(distance=5))
    tags, radii = gb.radius_tags, gb.born_radii
    np.testing.assert_array_equal(tags, [12, 7])
    if first:
        np.testing.assert_allclose(radii, 1.41, rtol=1e-14)
    else:
        assert np.all(radii > 1.41)
    tags[0] = 99
    assert gb.radius_tags[0] == 12
    driver.run(_frame(distance=3, charge=0.0))
    assert gb.polar_energy == 0
    assert np.all(gb.born_radii > radii)


@needs_neighbor
def test_run_rejects_inadequate_list(model):
    gb = model([1.5], [0.8], model.Mode.CutoffNonPeriodic, 5)
    driver = av.Evaluate(device="cuda", units="real").set_evaluator(gb)
    driver.set_neighbor(
        av.NeighborList(4.5, 1) if model is cuda.GbObc1 else av.NeighborList(5, 0)
    )
    with pytest.raises((RuntimeError, ValueError), match="cutoff|skin"):
        driver.run(_frame())


def test_run_contained_neutral_screener(model):
    frame = _frame(distance=0.7)
    frame["atoms"].insert("type_id", np.array([0, 1], dtype=np.uint64))
    frame["atoms"].insert("charge", np.array([1.0, 0.0]))
    host_model = av.GbObc1 if model is cuda.GbObc1 else av.GbObc2
    host = host_model([1.2, 2.4], [0.85, 0.92])
    gpu = model([1.2, 2.4], [0.85, 0.92])
    av.single_point(frame, host)
    expected = np.array(frame["atoms"]["fx"])
    av.single_point(frame, gpu, device="cuda")
    np.testing.assert_allclose(gpu.born_radii, host.born_radii, rtol=1e-9)
    np.testing.assert_allclose(frame["atoms"]["fx"], expected, rtol=1e-9)


@needs_neighbor
def test_run_keeps_type_and_radius_with_tag_after_reordering(model):
    frame = _frame()
    atoms = frame["atoms"]
    atoms.insert("type_id", np.array([0, 1], dtype=np.uint64))
    gb = model([1.5, 1.7], [0.8, 0.9], model.Mode.CutoffNonPeriodic, 5)
    driver = av.Evaluate(device="cuda", units="real").set_evaluator(gb)
    driver.set_neighbor(av.NeighborList(5, 0.5))
    driver.run(frame)
    radii = gb.born_radii
    forces = np.array(frame["atoms"]["fx"])
    for key in ("tag", "type_id", "charge", "x"):
        frame["atoms"].insert(key, np.asarray(frame["atoms"][key])[::-1].copy())
    driver.run(frame)
    np.testing.assert_array_equal(frame["atoms"]["tag"], [7, 12])
    np.testing.assert_array_equal(frame["atoms"]["type_id"], [1, 0])
    np.testing.assert_array_equal(gb.radius_tags, [7, 12])
    np.testing.assert_allclose(gb.born_radii, radii[::-1], rtol=1e-9)
    np.testing.assert_allclose(frame["atoms"]["fx"], forces[::-1], rtol=1e-9)
