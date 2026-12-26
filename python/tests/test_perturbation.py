"""Fixed-coordinate paired energy and derivative snapshots."""

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS", "ATV_BUILD_EVALUATE")

from atomiverse import NeighborList, SoftCorePerturbation
from atomiverse.potentials.pair import CoulSoft, LJSoft


@pytest.fixture
def n_atoms():
    return 27


def test_run_preserves_geometry_and_orders_snapshots(argon_frame, n_atoms):
    frame = argon_frame
    atoms = frame["atoms"]
    atoms.insert("tag", np.arange(n_atoms, dtype=np.int32)[::-1].copy())
    before = np.column_stack([atoms[key] for key in "xyz"])[np.argsort(atoms["tag"])]
    pair = LJSoft(1, 3, 4)
    window = SoftCorePerturbation(pair, NeighborList(4, 0.3), units="lj")
    ab = window.run(frame, 0, 0.6)
    assert ab.energy_a == 0
    assert ab.delta_energy == ab.energy_b == float(frame.meta["energy"]) < 0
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
    assert bb.delta_energy == 0
    assert bb.derivative_a == bb.derivative_b == ab.derivative_b


def test_run_rejects_invalid_windows_before_evaluation(argon_frame):
    pair = LJSoft(1, 3, 4, p=0.5, lambda_=0.3)
    window = SoftCorePerturbation(pair, NeighborList(4, 0.3), units="lj")
    for a, b in [(0, 1), (-0.1, 0.4), (0.2, np.nan), (np.inf, 0.5)]:
        with pytest.raises(ValueError, match="lambda_"):
            window.run(argon_frame, a, b)
        assert pair.lambda_ == 0.3
        assert "energy" not in argon_frame.meta
    assert window.run(argon_frame, 0, 0.5).delta_energy < 0


def test_run_recovers_after_missing_charges(argon_frame, n_atoms):
    window = SoftCorePerturbation(CoulSoft(4, 3), NeighborList(4, 0.3), units="lj")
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
