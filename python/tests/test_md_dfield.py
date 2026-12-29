"""Local displacement field registration and continued force initialization."""

import gc

import numpy as np
import pytest
from _domains import skip_module_unless
from _precision import tolerance

skip_module_unless("ATV_BUILD_MD")

from atomiverse._binding import _cpp
from atomiverse.md import MD, FixDfield
from atomiverse.neighbor import NeighborList


@pytest.fixture(params=["cpu", "cuda"] if hasattr(_cpp, "_CudaMD") else ["cpu"])
def device(request):
    return request.param


def test_set_evaluator_keeps_field_and_requires_charge(device, argon_frame, n_atoms):
    sim = MD(dt=0.001, units="lj", device=device)
    sim.set_neighbor(NeighborList(2.0, 0.5))
    sim.set_evaluator(FixDfield(0.25, 0, 0, device=device))
    gc.collect()
    with pytest.raises(RuntimeError, match="charge"):
        sim.run(argon_frame, 0)
    argon_frame["atoms"].insert("charge", np.zeros(n_atoms))
    sim.run(argon_frame, 0)
    np.testing.assert_array_equal(argon_frame["atoms"]["fx"], 0)


def test_run_refreshes_first_kick_after_edits(device, argon_frame, n_atoms):
    argon_frame["atoms"].insert("charge", np.ones(n_atoms))
    field = FixDfield(0, 0, 0, device=device)
    sim = MD(dt=0.001, device=device, units="lj")
    sim.set_neighbor(NeighborList(2.0, 0.5))
    sim.set_evaluator(field)
    sim.run(argon_frame, 1)
    field.set_field(Dx=0.25, Dy=-0.125, Dz=0.5)
    field.set_polarization_feedback(True)
    assert (field.Dx, field.Dy, field.Dz, field.polarization_feedback) == (0.25, -0.125, 0.5, True)
    control = argon_frame.copy()
    fresh = MD(dt=0.001, device=device, units="lj")
    fresh.set_neighbor(NeighborList(2.0, 0.5))
    fresh.set_evaluator(FixDfield(0.25, -0.125, 0.5, True, device=device))
    sim.run(argon_frame, 1)
    fresh.run(control, 1)
    for name in ("vx", "vy", "vz", "fx", "fy", "fz"):
        np.testing.assert_allclose(argon_frame["atoms"][name], control["atoms"][name], rtol=1e-9, atol=1e-12)
    assert field.last_energy == pytest.approx(argon_frame.meta["energy"], abs=1e-12)
    assert field.last_Ez == pytest.approx(0.5 - 4 * np.pi * field.last_Pz, abs=1e-12)


def test_run_unwraps_crossing_charge(device, argon_frame, n_atoms):
    atoms = argon_frame["atoms"]
    atoms.insert("charge", np.ones(n_atoms))
    atoms.insert("vz", np.full(n_atoms, 4.0))
    initial = np.asarray(atoms["z"]).sum()
    field = FixDfield(0, 0, 0, device=device)
    sim = MD(dt=1.0, units="lj", device=device)
    sim.set_neighbor(NeighborList(2.0, 0.5))
    sim.set_evaluator(field)
    sim.run(argon_frame, 1)
    assert max(argon_frame["atoms"]["iz"]) == 1
    # Each unwrapped z reaches two box edges; the roundings of the atoms add in quadrature.
    bound = tolerance(device, 1e-12, np.sqrt(n_atoms) * 2 * 6.8 / 6.8**3, "integration")
    assert field.last_Pz == pytest.approx((initial + 4 * n_atoms) / 6.8**3, abs=bound)


def test_run_after_other_borrower_is_destroyed(device, argon_frame, n_atoms):
    argon_frame["atoms"].insert("charge", np.ones(n_atoms))
    field = FixDfield(0.25, 0, 0, device=device)
    first = MD(dt=0.001, units="lj", device=device)
    second = MD(dt=0.001, units="lj", device=device)
    for driver in (first, second):
        driver.set_neighbor(NeighborList(2.0, 0.5))
        driver.set_evaluator(field)
    del driver
    first.run(argon_frame, 3)
    twin = argon_frame.copy()
    second.run(twin, 3)
    del second
    gc.collect()
    first.run(argon_frame, 3)
    np.testing.assert_allclose(argon_frame["atoms"]["vx"], twin["atoms"]["vx"], rtol=1e-9)
    assert field.last_energy == pytest.approx(twin.meta["energy"], abs=1e-12)
