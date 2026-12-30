"""Whole-system velocity rescaling through MD.set_thermostat.

LAMMPS 2025-07-22, periodic 12-cube, units lj, unit mass and sigma, shifted
lj/cut 2.5, skin 0.3, timestep 0.002, fix nve then fix temp/rescale.
Run 6 start 0 stop 6 with thermo_modify norm no.
Pins are thermo pe/ke, extract_fix("bath",0,0) and gather_atoms v by tag.
"""

import atomiverse as atv
import numpy as np
import pytest
from _bath import bath_frame
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")


def test_device_error_identifies_supported_driver(monkeypatch):
    md = atv.md.MD(units="lj")
    monkeypatch.setattr(md, "_device", "cuda")
    with pytest.raises(ValueError, match=r"TempRescale requires MD\(device='cpu'\)"):
        md.set_thermostat(atv.md.thermostat.TempRescale(1, 1, 1, 0, 1))


def test_parameters_are_read_only():
    bath = atv.md.thermostat.TempRescale(every=2, T_start=3, T_stop=0, window=0.05, fraction=0.5)
    assert (bath.every, bath.T_start, bath.T_stop, bath.window, bath.fraction) == (2, 3, 0, 0.05, 0.5)
    with pytest.raises(AttributeError):
        bath.fraction = 1
    with pytest.raises(ValueError, match="every"):
        atv.md.thermostat.TempRescale(0, 3, 0, 0.05, 0.5)


def test_shifted_lj_ramp_by_tag():
    # epsilon=1, fix bath all temp/rescale 2 3 0 0.05 0.5
    frame = bath_frame(interacting=True)
    md = atv.md.MD(device="cpu", units="lj")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.002))
    md.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    md.set_evaluator(atv.potentials.pair.LJCut(1.0, 1.0, 2.5))
    md.set_thermostat(atv.md.thermostat.TempRescale(2, 3, 0, 0.05, 0.5))
    md.set_run_span(0, 6)
    for count in (0, 1, 2, 3):
        md.run(frame, count)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    velocities = [
        [0.8077652142056881, 0.8000739869643598, 0.7916199012203824],
        [-0.8111302048011816, -0.7841009869712937, -0.7859980381969464],
        [0.00336499059549307, -0.01597299999306584, -0.005621863023436008],
    ]
    got = np.column_stack([atoms["v" + c] for c in "xyz"])[order]
    np.testing.assert_allclose(got, velocities, rtol=1e-8, atol=0)
    assert frame.meta["energy"] == pytest.approx(-1.3581814076958239, rel=1e-8)
    assert frame.meta["kinetic"] == pytest.approx(1.9050513210499638, rel=1e-8)
    assert frame.meta["thermostat_energy"] == pytest.approx(1.1958138475352493, rel=1e-8)
