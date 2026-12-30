"""Public spherical torsion calls on the C++ right-angle fixture."""

import gc
from math import nan, radians

import atomiverse as atv
import numpy as np
import pytest

dihedral = atv.potentials.dihedral


@pytest.mark.parametrize("driver_type", [atv.Evaluate, atv.md.MD])
def test_run_spherical(bonded_frame, driver_type):
    # Same -2 cos(phi) as DihedralSpherical.LaunchHonorsIndependentForceAndVirialRequests.
    term = dihedral.SphericalTerm(2, -1, 0, 0, 0, 1, 2, 0, 2, 2)
    driver = driver_type(device="cpu", units="lj")
    driver.set_evaluator(dihedral.Spherical([[term]]))
    gc.collect()
    if driver_type is atv.md.MD:
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        driver.run(bonded_frame, 0)
    else:
        driver.run(bonded_frame)
    assert bonded_frame.meta["energy_dihedral"] == bonded_frame.meta["energy"] == 0
    assert np.shape(bonded_frame.meta["stress"]) == (6,)
    assert bonded_frame["atoms"]["fz"][0] == 2


def test_read_only_terms():
    term = dihedral.SphericalTerm(-0.63, 1.25, radians(-41), 1.3, 2.5, radians(14), -0.2, 1, radians(83), 0.7)
    style = dihedral.Spherical([[], [term]])
    with pytest.raises(AttributeError):
        term.K = 1
    style.terms[1].clear()
    assert style.terms[1][0].K == 1.25
    assert style.terms[1][0].a == radians(-41)
    with pytest.raises(AttributeError):
        style.terms = []


def test_reject_nonfinite():
    with pytest.raises(ValueError, match="finite"):
        dihedral.Spherical([[dihedral.SphericalTerm(nan, 1, 0, 0, 0, 1, 2, 0, 2, 2)]])


def test_reject_empty_referenced_row(bonded_frame):
    term = dihedral.Spherical([[], [dihedral.SphericalTerm(2, -1, 0, 0, 0, 1, 2, 0, 2, 2)]])
    with pytest.raises(RuntimeError, match="dihedral type"):
        atv.Evaluate(device="cpu", units="lj").set_evaluator(term).run(bonded_frame)
