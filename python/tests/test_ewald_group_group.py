"""Direct Ewald energy and force on selected ions through Evaluate."""

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
import molpy

# LAMMPS 2025.7.22.4.0, units lj, this cell, charges and positions.
# compute group/group pair yes kspace yes, special_bonds 1 1 1, table 0,
# coul/long 10, gewald .3, kmax/ewald 10 10 10. Exact pins sum the
# kspace-only compute and a pair-only lepton/coul 10 qi*qj*erfc(0.3*r)/r.
# Match the squared mode radius 1.00001 * (2*pi*10/24)^2.
ACCURACY = 5.389683775113719e-09
XYZ = np.array([[0.8, 2, 3], [4, 3.3, 2.4], [6.2, 5, 6.4], [11, 4.2, 8], [23.1, 4.1, 5.6], [17, 16, 19]])
OVERLAP = [1, 3, 3, 2, 2, 0]
DISJOINT = [1, 1, 1, 2, 2, 0]


@pytest.fixture
def ions():
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(24.0)
    atoms = molpy.Block()
    for axis, values in zip("xyz", XYZ.T, strict=True):
        atoms.insert(axis, values.copy())
    atoms.insert("charge", np.array([1.0, -0.5, 0.75, -1.25, 0.5, -0.5]))
    atoms.insert("group_mask", np.array(OVERLAP, dtype=np.uint64))
    atoms.insert("mass", np.ones(6))
    atoms.insert("tag", np.arange(1, 7, dtype=np.int32))
    atoms.insert("type_id", np.zeros(6, dtype=np.uint64))
    frame["atoms"] = atoms
    return frame


def measure(**options):
    sim = atv.Evaluate(units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(10.0, 0.5))
    sim.set_observer(atv.longrange.EwaldGroupGroup(0.3, 10.0, ACCURACY, **options))
    return sim


@pytest.mark.parametrize(
    "screening,mask,expected",
    [
        ("as26", DISJOINT, [0.01280779313964828, 0.0471131127243425, -0.022215810389219777, -0.009450826328951549]),
        ("exact", DISJOINT, [0.012807764230925726, 0.04711311562005462, -0.022215810979361202, -0.009450825034409274]),
        ("as26", OVERLAP, [-0.1305995755016925, 0.07340989886027086, -0.013220277891730163, -0.023005980859687268]),
        ("exact", OVERLAP, [-0.13059961974403056, 0.07340990084626663, -0.013220278612614525, -0.023005978087491732]),
    ],
)
def test_run_crosses_periodic_face(ions, screening, mask, expected):
    sim = measure(screening=screening)
    for reverse in (False, True):
        bits = np.array(mask, dtype=np.uint64)
        if reverse:
            bits = ((bits & 1) << 1) | ((bits & 2) >> 1)
        ions["atoms"]["group_mask"] = bits | 8
        sim.run(ions)
        assert ions.meta["ewald_group_energy"] == pytest.approx(expected[0], rel=1e-8, abs=0)
        np.testing.assert_allclose(
            ions.meta["ewald_group_force"], np.array(expected[1:]) * (-1 if reverse else 1), rtol=1e-8, atol=0
        )
