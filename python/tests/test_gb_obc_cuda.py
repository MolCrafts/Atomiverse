"""Borrowed CUDA solvents on the public single-point driver."""

import gc
import math

import atomiverse as atv
import numpy as np
import pytest
from _domains import skip_module_unless
from _precision import tolerance
from atomiverse._binding import _cpp

skip_module_unless("ATV_BUILD_POTENTIALS")
if not (hasattr(_cpp, "_CudaGbObc1") and hasattr(_cpp, "_CudaGbObc2")):
    pytest.skip("requires CUDA OBC solvents with Evaluate", allow_module_level=True)

from atomiverse.potentials import cuda
from gb_obc_helpers import _frame

needs_neighbor = pytest.mark.skipif(not hasattr(_cpp._CudaEvaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")


@pytest.fixture(params=[cuda.GbObc1, cuda.GbObc2])
def model(request):
    return request.param


def test_set_evaluator_retains_temporary_and_uses_default_gamma(model):
    assert model.Mode is atv.potentials.GbObc2.Mode
    driver = atv.Evaluate(device="cuda", units="real").set_evaluator(model([1.5], [0.8]))
    gc.collect()
    frame = _frame()
    driver.run(frame)
    gamma = 28.3919551 / (4 * math.pi) if model is cuda.GbObc1 else 2.25936
    explicit = model([1.5], [0.8], gamma=gamma)
    atv.single_point(_frame(), explicit, device="cuda")
    assert frame.meta["energy"] == pytest.approx(explicit.polar_energy + explicit.ace_energy, rel=1e-13)
    with pytest.raises(ValueError, match="same device"):
        atv.Evaluate().set_evaluator(explicit)


@pytest.mark.parametrize("missing", ["charge", "type_id"])
def test_run_requires_fields(model, missing):
    with pytest.raises(RuntimeError, match=missing):
        atv.single_point(_frame(missing=missing), model([1.5], [0.8]), device="cuda")


@needs_neighbor
def test_run_boundary_and_snapshots(model):
    first = model is cuda.GbObc1
    gb = model([1.5], [0.8], model.Mode.CutoffNonPeriodic, 5)
    driver = atv.Evaluate(device="cuda", units="real").set_evaluator(gb)
    driver.set_neighbor(atv.neighbor.NeighborList(5, 0 if first else 0.5))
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
    driver = atv.Evaluate(device="cuda", units="real").set_evaluator(gb)
    driver.set_neighbor(atv.neighbor.NeighborList(4.5, 1) if model is cuda.GbObc1 else atv.neighbor.NeighborList(5, 0))
    with pytest.raises((RuntimeError, ValueError), match=r"cutoff|skin"):
        driver.run(_frame())


if hasattr(_cpp._Evaluate, "set_neighbor"):

    def test_run_contained_neutral_screener(model):
        frame = _frame(distance=0.7)
        frame["atoms"].insert("type_id", np.array([0, 1], dtype=np.uint64))
        frame["atoms"].insert("charge", np.array([1.0, 0.0]))
        host_model = atv.potentials.GbObc1 if model is cuda.GbObc1 else atv.potentials.GbObc2
        host = host_model([1.2, 2.4], [0.85, 0.92])
        gpu = model([1.2, 2.4], [0.85, 0.92])
        atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(2, 0.5)).set_evaluator(host).run(frame)
        expected = np.array(frame["atoms"]["fx"])
        atv.single_point(frame, gpu, device="cuda")
        # 1/B = 1/(rho - 0.09) - tanh(psi)/rho: each of the two terms rounds, and
        # so do the reciprocal lengths of the descreening sum below them (five).
        amplification = np.max(np.asarray(host.born_radii) / (np.array([1.2, 2.4]) - 0.09))
        rtol = tolerance("cuda", 1e-9, (2 + 5) * amplification)
        np.testing.assert_allclose(gpu.born_radii, host.born_radii, rtol=rtol)
        np.testing.assert_allclose(frame["atoms"]["fx"], expected, rtol=rtol)
