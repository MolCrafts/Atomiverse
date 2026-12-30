"""Unsigned harmonic inversion with the first atom at the centre."""

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv


@pytest.mark.parametrize("driver", ["evaluate", pytest.param("md", marks=needs("ATV_BUILD_MD"))])
def test_inversion(bonded_frame, driver):
    # The unreflected 17-degree case in ImproperInversionHarmonic.LaunchMatchesAsymmetricInversion.
    frame = bonded_frame
    frame.box = molpy.Box.cube(12.0)
    atoms = frame["atoms"]
    atoms["x"][:] = [11.75, 1.0, 11.25, 0.0]
    atoms["y"][:] = [0.25, 0.625, 1.375, 11.375]
    atoms["z"][:] = [11.625, 11.375, 0.125, 0.375]
    term = atv.potentials.improper.InversionHarmonic(K=[3.75], omega0=[np.deg2rad(17)])
    if driver == "evaluate":
        atv.Evaluate(units="lj").set_evaluator(term).run(frame)
    else:
        md = atv.md.MD(units="lj")
        md.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        md.set_neighbor(atv.neighbor.NeighborList(4.0, 0.3))
        md.set_evaluator(term)
        md.run(frame, 0)
    assert frame.meta["energy_improper"] == pytest.approx(2.459084800959136, rel=1e-8)
    assert frame.meta["energy"] == frame.meta["energy_improper"]
    assert np.shape(frame.meta["stress"]) == (6,)
    for key in ("fx", "fy", "fz"):
        assert np.shape(frame["atoms"][key]) == (4,)


def test_rejects_mismatched_coefficients():
    with pytest.raises(ValueError, match="equal length"):
        atv.potentials.improper.InversionHarmonic([3.75], [0.2, 0.3])


def test_coefficients_are_read_only():
    term = atv.potentials.improper.InversionHarmonic([3.75], [0.2])
    assert term.K == [3.75]
    assert term.omega0 == [0.2]
    with pytest.raises(AttributeError):
        term.K = [2.0]
    with pytest.raises(AttributeError):
        term.omega0 = [0.0]
