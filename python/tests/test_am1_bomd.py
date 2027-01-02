"""Public AM1 setup and continuation in metal units."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD", "ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv


@pytest.fixture(params=[False, True], ids=["native", "sqm"])
def translating_h2(request):
    frame = molpy.Frame(
        {
            "atoms": {
                "atomic_number": np.ones(2, dtype=np.uint32),
                "mass": np.ones(2),
                "x": np.zeros(2),
                "y": np.zeros(2),
                "z": np.array([0.0, 0.741]),
                "vx": np.full(2, 10.0),
                "vy": np.zeros(2),
                "vz": np.zeros(2),
            }
        }
    )
    frame.meta["units_style"] = "metal"
    method = atv.semiempirical.AM1(device="cpu", sto6g=request.param)
    assert method.sto6g is request.param
    md = atv.md.MD(device="cpu", units="metal")
    md.set_neighbor(atv.neighbor.NeighborList(2.0, 0.3))
    md.set_evaluator(method)
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.1 / 1000))
    md.run(frame, 0)
    return md, method, frame


def test_run_zero_publishes_initial_force_and_energy(translating_h2):
    _, method, frame = translating_h2
    assert frame.meta["energy"] == pytest.approx(method.last_energy(), abs=1e-12)
    fz = np.array(frame["atoms"]["fz"])
    assert fz[0] != 0
    reference = atv.semiempirical.AM1(sto6g=method.sto6g).calc_forces(frame)
    np.testing.assert_allclose(fz, reference[:, 2], rtol=1e-9)


def test_run_continues_transverse_motion_in_picoseconds(translating_h2):
    md, _, frame = translating_h2
    # The bond force acts along z only. Each 0.1 fs adds 0.001 Å along x.
    for step in (1, 2):
        md.run(frame, 1)
        np.testing.assert_allclose(np.asarray(frame["atoms"]["x"]), step * 0.001, atol=1e-12, rtol=0)
