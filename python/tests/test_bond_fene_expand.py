"""Public expanded FENE constructor and signed force."""

import math

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS", "ATV_BUILD_MD")

import atomiverse as atv
from atomiverse.driver import Evaluate
from atomiverse.md import MD
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.bond import FeneExpand
from test_pair_mirrors import DEVICES, _frame


def test_constructor_requires_matching_types():
    with pytest.raises(ValueError, match="equal nonempty"):
        FeneExpand([30], [1.5], [1], [1], [])


@pytest.mark.parametrize("driver", [MD, Evaluate])
@pytest.mark.parametrize("device", DEVICES)
def test_run_uses_signed_shift(driver, device):
    frame = _frame([(0, 0, 0), (0.5, 0, 0)], [0, 0], None, bonds=[(0, 1)])
    sim = driver(device=device, units="lj")
    sim.set_neighbor(NeighborList(3.0, 0.3))
    sim.set_evaluator(FeneExpand([30], [1.5], [1], [1], [1.5]))
    if driver is MD:
        sim.set_integrator(VelocityVerlet(1e-5))
        sim.run(frame, 0)
    else:
        sim.run(frame)
    assert frame.meta["energy"] == pytest.approx(1 - 33.75 * math.log(5 / 9), rel=1e-12)
    np.testing.assert_allclose(frame["atoms"]["fx"], [-30, 30], rtol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_evaluate_selects_per_type_coefficients(device):
    frame = _frame([(0, 0, 0), (1, 0, 0), (2.25, 0, 0)], [0] * 3, None, bonds=[(0, 1), (1, 2)])
    frame["bonds"].insert("type_id", np.array([0, 1], dtype=np.uint64))
    sim = Evaluate(device=device, units="lj")
    sim.set_evaluator(FeneExpand([30, 12], [1.5, 2], [1, 0], [1, 1], [0, 0.25]))
    sim.run(frame)
    # Both shifted lengths equal one. Only the first bond has a core.
    expected = 1 - 33.75 * math.log(5 / 9) - 24 * math.log(0.75)
    assert frame.meta["energy"] == pytest.approx(expected, rel=1e-12)
    np.testing.assert_allclose(frame["atoms"]["fx"], [30, -14, -16], rtol=1e-12)


@pytest.mark.parametrize("driver", [atv.Evaluate, atv.md.MD])
def test_run_bonded_wca(driver):
    frame = _frame([(0, 0, 0), (1, 0, 0)], [0, 0], None, bonds=[(0, 1)])
    sim = driver(device="cpu", units="lj")
    sim.set_neighbor(NeighborList(2.5, 0.3))
    sim.set_evaluator(atv.potentials.bond.Fene(K=[30], R0=[1.5], epsilon=[0.8], sigma=[1]))
    if driver is MD:
        sim.set_integrator(VelocityVerlet(1e-5))
        sim.run(frame, 0)
    else:
        sim.run(frame)

    # Axial dimer from Evaluate.RunSeparatesBondedFeneCoreFromNonbondedRepulsion.
    assert frame.meta["energy_bond"] == pytest.approx(20.637799940446516, rel=1e-8, abs=0)
    assert frame.meta["energy_pair"] == 0
    assert np.shape(frame["atoms"]["fx"]) == (2,)
    assert np.shape(frame.meta["stress"]) == (6,)


def test_fene_rejects_incomplete_or_negative_core():
    with pytest.raises(TypeError):
        atv.potentials.bond.Fene([30], [1.5], epsilon=[1])
    with pytest.raises(ValueError, match="epsilon"):
        atv.potentials.bond.Fene([30], [1.5], [-1], [1])
