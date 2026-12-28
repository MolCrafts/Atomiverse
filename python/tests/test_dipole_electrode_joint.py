"""Borrowed joint solver lifetime and periodic charge writeback."""

import gc

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")
from atomiverse.md import DipoleElectrodeJoint
from atomiverse.md import MD, ConstPotBO
from atomiverse.md.integrator import VelocityVerlet
from test_md_electrode_response import cell


def test_run_preserves_joint_diagnostics():
    frame = cell()
    solver = DipoleElectrodeJoint(2, [0, 0, 0], 0.2, 32, 1e-18)
    solver.add_electrode(1, 0).add_electrode(2, 1)
    sim = MD(units="metal").set_integrator(VelocityVerlet(0.001))
    sim.set_observer(solver)
    with pytest.raises(ValueError, match="already attached"):
        MD(units="metal").set_observer(solver)
    with pytest.raises(ValueError, match="already has"):
        sim.set_observer(ConstPotBO(1))
    sim.run(frame, 0)
    del sim
    gc.collect()
    q = np.asarray(frame["atoms"]["charge"])
    assert q[0] < 0 < q[1]
    assert solver.last_joint_converged
    assert solver.total_charge(1) == q[1]
    assert solver.charging_work == pytest.approx(-q[1])
    assert frame.meta["energy"] == pytest.approx(-q[1] / 2)
    assert solver.neutrality_residual <= 1e-12
    assert not any(solver.last_mu)
