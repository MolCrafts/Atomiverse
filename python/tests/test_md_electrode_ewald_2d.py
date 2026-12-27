"""Public Gaussian slab registration, diagnostics and Frame write-back."""

import gc

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")
from atomiverse.md import MD, ConstPotBO
from atomiverse.md.integrator import VelocityVerlet
from test_md_electrode_response import cell


@pytest.mark.parametrize("split", [(0, 5, 0.1), (0.3, -1, 0.1), (0.3, 5, 1)])
def test_constructor_rejects_invalid_split(split):
    with pytest.raises(ValueError, match="alpha"):
        ConstPotBO(1, *split)


def test_run_requires_global_neutrality():
    bo = ConstPotBO(1, 0.25, 15, 1e-18).add_electrode(1, 0)
    bo.global_electroneutrality = False
    sim = MD(units="metal").set_integrator(VelocityVerlet(0.001))
    sim.set_observer(bo)
    with pytest.raises(ValueError, match="global neutrality"):
        sim.run(cell(), 0)


def test_run_keeps_diagnostics_after_driver_release():
    frame = cell()
    bo = ConstPotBO(eta=1, alpha=0.25, cutoff=15, accuracy=1e-18)
    bo.add_electrode(1, 0).add_electrode(2, 1, 1.5)
    sim = MD(units="metal").set_integrator(VelocityVerlet(0.001))
    sim.set_observer(bo)
    with pytest.raises(ValueError, match="already attached"):
        MD(units="metal").set_observer(bo)
    sim.run(frame, 0)
    del sim
    gc.collect()
    q = np.asarray(frame["atoms"]["charge"])
    assert q[0] < 0 < q[1]
    matrix = np.reshape(bo.last_matrix, (2, 2))
    np.testing.assert_allclose(
        matrix @ q, np.array([0, 1]) + bo.potential_offset, atol=1e-12, rtol=0
    )
    assert bo.constrained_residual < 1e-12
    assert frame.meta["energy"] == pytest.approx(q @ matrix @ q / 2, rel=1e-12)
