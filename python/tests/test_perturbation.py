"""Fixed-coordinate paired energy and derivative snapshots."""

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

from atomiverse.neighbor import NeighborList
from atomiverse.perturbation import SoftCorePerturbation
from atomiverse._binding import _cpp
from atomiverse.potentials.pair import CoulSoft, LJSoft


@pytest.fixture(params=["cpu", "cuda"] if hasattr(_cpp, "_CudaMD") else ["cpu"])
def device(request):
    return request.param


@pytest.fixture
def n_atoms():
    return 27


def test_run_preserves_geometry_and_orders_snapshots(device, argon_frame, n_atoms):
    frame = argon_frame
    atoms = frame["atoms"]
    atoms.insert("tag", np.arange(n_atoms, dtype=np.int32)[::-1].copy())
    atoms["x"][0] += 0.1  # Break lattice symmetry for the force check.
    before = np.column_stack([atoms[key] for key in "xyz"])[np.argsort(atoms["tag"])]
    pair = LJSoft(1, 3, 4)
    window = SoftCorePerturbation(pair, NeighborList(4, 0.3), units="lj", device=device)
    ab = window.run(frame, 0, 0.6)
    assert ab.energy_a == 0
    assert ab.delta_energy == ab.energy_b == float(frame.meta["energy"]) < 0
    force_b = frame["atoms"]["fx"].copy()
    stress_b = np.array(frame.meta["stress"])
    assert np.any(force_b)
    assert pair.lambda_ == 0.6
    assert pair.dU_dlambda() == ab.derivative_b
    with pytest.raises(AttributeError):
        ab.energy_b = 0
    bc = window.run(frame, 0.6, 1)
    assert (bc.energy_a, bc.derivative_a) == (ab.energy_b, ab.derivative_b)
    ba = window.run(frame, 0.6, 0)
    assert ba == (ab.energy_b, 0, -ab.delta_energy, ab.derivative_b, ab.derivative_a)
    atoms = frame["atoms"]
    after = np.column_stack([atoms[key] for key in "xyz"])[np.argsort(atoms["tag"])]
    np.testing.assert_array_equal(after, before)
    np.testing.assert_array_equal(atoms["fx"], 0)
    bb = window.run(frame, 0.6, 0.6)
    np.testing.assert_array_equal(frame["atoms"]["fx"], force_b)
    np.testing.assert_array_equal(frame.meta["stress"], stress_b)
    assert bb.delta_energy == 0
    assert bb.derivative_a == bb.derivative_b == ab.derivative_b


def test_run_rejects_invalid_windows_before_evaluation(device, argon_frame):
    pair = LJSoft(1, 3, 4, p=0.5, lambda_=0.3)
    window = SoftCorePerturbation(pair, NeighborList(4, 0.3), units="lj", device=device)
    for a, b in [(0, 1), (-0.1, 0.4), (0.2, np.nan), (np.inf, 0.5)]:
        with pytest.raises(ValueError, match="lambda_"):
            window.run(argon_frame, a, b)
        assert pair.lambda_ == 0.3
        assert "energy" not in argon_frame.meta
    assert window.run(argon_frame, 0, 0.5).delta_energy < 0


def test_run_recovers_after_missing_charges(device, argon_frame, n_atoms):
    window = SoftCorePerturbation(
        CoulSoft(4, 3), NeighborList(4, 0.3), units="lj", device=device
    )
    with pytest.raises(RuntimeError, match="charge"):
        window.run(argon_frame, 0, 1)
    argon_frame["atoms"].insert("charge", np.ones(n_atoms))
    assert window.run(argon_frame, 0, 1).delta_energy > 0


def test_constructor_requires_exclusive_soft_term():
    neighbor = NeighborList(4, 0.3)
    with pytest.raises(TypeError, match="LJSoft"):
        SoftCorePerturbation(object(), neighbor)
    pair = LJSoft(1, 3, 4)
    window = SoftCorePerturbation(pair, neighbor)
    with pytest.raises(RuntimeError, match="attached"):
        SoftCorePerturbation(pair, NeighborList(4, 0.3))
    del window
    SoftCorePerturbation(pair, NeighborList(4, 0.3))


@pytest.mark.parametrize("charged", [False, True])
def test_run_coincident_sites_require_softening(device, argon_frame, n_atoms, charged):
    atoms = argon_frame["atoms"]
    for axis in "xyz":
        atoms[axis][1] = atoms[axis][0]
    if charged:
        atoms.insert("charge", np.ones(n_atoms))
        term = CoulSoft(2, 1)
    else:
        term = LJSoft(1, 1, 2)
    window = SoftCorePerturbation(term, NeighborList(2, 0.3), units="lj", device=device)
    result = window.run(argon_frame, 0, 0.5)
    assert result.energy_b > 0
    assert result.derivative_b > result.derivative_a > 0
    for axis in "xyz":
        np.testing.assert_array_equal(argon_frame["atoms"]["f" + axis], 0)
    with pytest.raises(RuntimeError, match="coincident"):
        window.run(argon_frame, 0.5, 1)
    with pytest.raises(RuntimeError, match="successful run"):
        term.dU_dlambda()
    with pytest.raises(RuntimeError, match="coincident"):
        window.run(argon_frame, 1, 0.5)
    assert window.run(argon_frame, 0, 0.5) == result
    if charged:
        argon_frame["atoms"]["charge"][:] = 0
        assert window.run(argon_frame, 1, 1) == (0,) * 5
    else:
        argon_frame["atoms"]["x"][1] += 1
        assert window.run(argon_frame, 0, 1).energy_b != result.energy_b


def test_run_rebuilds_for_new_neighbors(device, argon_frame):
    window = SoftCorePerturbation(
        LJSoft(1, 1, 2), NeighborList(2, 0.3), units="lj", device=device
    )
    assert window.run(argon_frame, 0.2, 0.7) == (0,) * 5
    atoms = argon_frame["atoms"]
    for axis in "xyz":
        atoms[axis][1] = atoms[axis][0]
    atoms["x"][1] += 1.2
    result = window.run(argon_frame, 0.2, 0.7)
    assert result.energy_b < result.energy_a < 0
