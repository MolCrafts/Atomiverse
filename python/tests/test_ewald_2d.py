"""Python registration of the complete open-z Coulomb interaction."""

import gc

import numpy as np
import pytest
from _domains import built, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
import molpy
from atomiverse._binding import _cpp
from atomiverse.longrange import Ewald2D


DEVICES = ["cpu", "cuda"] if hasattr(_cpp, "_CudaEvaluate") else ["cpu"]
DRIVERS = [atv.Evaluate] + ([atv.md.MD] if built("ATV_BUILD_MD") else [])


def test_public_type_and_device():
    assert atv.longrange.Ewald2D is Ewald2D
    slab = Ewald2D(alpha=1.35, cutoff=3.0)
    assert slab.device == "cpu"
    with pytest.raises(AttributeError):
        slab.device = "cuda"
    if "cuda" in DEVICES:
        gpu = Ewald2D(alpha=1.35, cutoff=3.0, device="cuda")
        assert gpu.device == "cuda"
        with pytest.raises(AttributeError):
            gpu.device = "cpu"
    else:
        with pytest.raises(ValueError, match="CUDA binding _CudaEwald2D"):
            Ewald2D(1.35, 3.0, device="cuda")


@pytest.mark.parametrize("driver", DRIVERS)
@pytest.mark.skipif("cuda" not in DEVICES, reason="needs ATV_BUILD_CUDA")
def test_set_evaluator_rejects_device_mismatch(driver):
    for device in DEVICES:
        other = "cpu" if device == "cuda" else "cuda"
        with pytest.raises(ValueError, match="same device"):
            driver(device=device, units="lj").set_evaluator(
                Ewald2D(1.35, 3.0, device=other)
            )


@pytest.mark.parametrize(
    "args", [(0, 3), (1, -1), (np.inf, 3), (1, 3, 0), (1, 3, 1), (1, 3, np.nan)]
)
@pytest.mark.parametrize("device", DEVICES)
def test_constructor_rejects_invalid_split(args, device):
    with pytest.raises(ValueError, match="Ewald2D"):
        Ewald2D(*args, device=device)


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


@pytest.fixture(params=DRIVERS)
def slab_run(request, device):
    if request.param is atv.Evaluate and not hasattr(_cpp._Evaluate, "set_neighbor"):
        pytest.skip("needs ATV_BUILD_NEIGHBOR")
    driver = request.param(units="lj", device=device)
    driver.set_neighbor(atv.neighbor.NeighborList(3.0, 0.2))
    driver.set_evaluator(Ewald2D(1.35, 3.0, device=driver.device))
    if request.param is not atv.Evaluate:
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        return driver, (0,)
    return driver, ()


def test_set_evaluator_retains_temporary(slab_run, argon_frame, n_atoms):
    driver, steps = slab_run
    argon_frame["atoms"].insert("charge", np.zeros(n_atoms))
    if driver.device == "cuda":
        del argon_frame["atoms"]["type_id"]
    gc.collect()
    driver.run(argon_frame, *steps)
    assert argon_frame.meta["energy"] == 0
    if steps:
        with pytest.raises(RuntimeError, match="already run"):
            driver.set_evaluator(Ewald2D(1.35, 3.0, device=driver.device))


def test_run_requires_explicit_charge(slab_run, argon_frame):
    driver, steps = slab_run
    with pytest.raises(RuntimeError, match="charge"):
        driver.run(argon_frame, *steps)


@pytest.mark.parametrize("tilt, error", [(0, "neutral"), (0.5, "orthorhombic")])
def test_run_enforces_native_slab_checks(slab_run, argon_frame, n_atoms, tilt, error):
    driver, steps = slab_run
    argon_frame.box = molpy.Box.from_lengths_tilts([8, 8, 8], [tilt, 0, 0])
    argon_frame["atoms"].insert("charge", np.full(n_atoms, 0.0 if tilt else 1.0))
    with pytest.raises(ValueError, match=error):
        driver.run(argon_frame, *steps)


@pytest.mark.parametrize("axis", [0, 1])
def test_run_requires_periodic_plane(slab_run, argon_frame, n_atoms, axis):
    driver, steps = slab_run
    argon_frame.box = molpy.Box.cube(8, pbc=[d != axis for d in range(3)])
    argon_frame["atoms"].insert("charge", np.zeros(n_atoms))
    with pytest.raises(RuntimeError, match="requires periodicity"):
        driver.run(argon_frame, *steps)
