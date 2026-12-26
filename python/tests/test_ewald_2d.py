"""Python registration of the complete open-z Coulomb interaction."""

import gc

import numpy as np
import pytest
from _domains import built, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as av
import molpy
from atomiverse._binding import _cpp
from atomiverse.longrange import Ewald2D


def test_public_type_and_device():
    assert av.Ewald2D is Ewald2D
    slab = Ewald2D(alpha=1.35, cutoff=3.0)
    assert slab.device == "cpu"
    with pytest.raises(AttributeError):
        slab.device = "cuda"


@pytest.mark.parametrize(
    "args", [(0, 3), (1, -1), (np.inf, 3), (1, 3, 0), (1, 3, 1), (1, 3, np.nan)]
)
def test_constructor_rejects_invalid_split(args):
    with pytest.raises(ValueError, match="Ewald2D"):
        Ewald2D(*args)


@pytest.fixture(params=[av.Evaluate] + ([av.MD] if built("ATV_BUILD_MD") else []))
def slab_run(request):
    if request.param is av.Evaluate and not hasattr(_cpp._Evaluate, "set_neighbor"):
        pytest.skip("needs ATV_BUILD_NEIGHBOR")
    driver = request.param(units="lj")
    driver.set_neighbor(av.NeighborList(3.0, 0.2))
    driver.set_evaluator(Ewald2D(1.35, 3.0))
    if request.param is not av.Evaluate:
        driver.set_integrator(av.VelocityVerlet(0.001))
        return driver, (0,)
    return driver, ()


def test_set_evaluator_retains_temporary(slab_run, argon_frame, n_atoms):
    driver, steps = slab_run
    argon_frame["atoms"].insert("charge", np.zeros(n_atoms))
    gc.collect()
    driver.run(argon_frame, *steps)
    assert argon_frame.meta["energy"] == 0
    if steps:
        with pytest.raises(RuntimeError, match="already run"):
            driver.set_evaluator(Ewald2D(1.35, 3.0))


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
