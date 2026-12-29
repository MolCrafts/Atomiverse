"""Direct Ewald energy and force on selected ions through Evaluate."""

import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
import molpy
from atomiverse._binding import _cpp

needs_neighbor = pytest.mark.skipif(not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")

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


@needs_neighbor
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


@needs_neighbor
@pytest.mark.parametrize(
    "mask,energy",
    [
        ([3, 3, 3, 0, 0, 0], -0.20251774825460103),
        ([0, 3, 0, 0, 0, 0], -0.01477759106991141),
        ([0, 2, 2, 2, 2, 0], 0.0),
    ],
)
def test_run_zero_net_force(ions, mask, energy):
    ions["atoms"]["group_mask"] = np.array(mask, dtype=np.uint64)
    measure().run(ions)
    assert ions.meta["ewald_group_energy"] == pytest.approx(energy, rel=1e-8, abs=0 if energy else 1e-12)
    np.testing.assert_allclose(ions.meta["ewald_group_force"], 0.0, atol=1e-12)


@needs_neighbor
def test_run_background_changes_only_energy(ions):
    measure(boundary=False).run(ions)
    off = ions.meta["ewald_group_energy"]
    force = ions.meta["ewald_group_force"]
    assert off == pytest.approx(-0.13225669775563542, rel=1e-8, abs=0)
    measure().run(ions)
    # Uniform compensating charge. QA=1.25, QB=-.5, Qintersection=.25.
    shift = -np.pi * (2 * 1.25 * (-0.5) - 0.25**2) / (2 * 24**3 * 0.3**2)
    assert ions.meta["ewald_group_energy"] - off == pytest.approx(shift, rel=1e-8, abs=0)
    np.testing.assert_array_equal(ions.meta["ewald_group_force"], force)


@needs_neighbor
def test_run_rebuilds_for_charged_frame_and_leaves_system_totals_alone(ions):
    ions["atoms"]["group_mask"] = np.full(6, 3, dtype=np.uint64)
    sim = atv.Evaluate(units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(10.0, 0.5))
    sim.set_evaluator(atv.longrange.CoulLong(0.3, 10.0))
    sim.set_evaluator(atv.longrange.KSpaceEwald(0.3, ACCURACY))
    sim.run(ions)
    stress = ions.meta["stress"]
    force = np.column_stack([ions["atoms"]["f" + k] for k in "xyz"])
    sim.set_observer(atv.longrange.EwaldGroupGroup(0.3, 10.0, ACCURACY))
    sim.run(ions)
    expected = pytest.approx(-0.3001675492055896, rel=1e-8, abs=0)
    assert ions.meta["energy"] == expected
    assert ions.meta["ewald_group_energy"] == expected
    np.testing.assert_array_equal(ions.meta["stress"], stress)
    np.testing.assert_array_equal(np.column_stack([ions["atoms"]["f" + k] for k in "xyz"]), force)
    ions["atoms"]["charge"][-1] = 0.25
    sim.run(ions)
    assert ions.meta["ewald_group_energy"] == pytest.approx(-0.3005051484115464, rel=1e-8, abs=0)
    np.testing.assert_allclose(ions.meta["ewald_group_force"], 0.0, atol=1e-12)


@needs_neighbor
@pytest.mark.parametrize("key", ["group_mask", "charge"])
def test_run_clears_measurement_on_missing_input(ions, key):
    sim = measure()
    sim.run(ions)
    del ions["atoms"][key]
    with pytest.raises((RuntimeError, ValueError), match=key):
        sim.run(ions)
    assert "ewald_group_force" not in ions.meta
    assert "ewald_group_energy" not in ions.meta


@needs_neighbor
@pytest.mark.parametrize("bad", [np.full(6, 2**31, dtype=np.uint64), np.ones(6), np.full(6, -1, dtype=np.int32)])
def test_run_requires_valid_mask(ions, bad):
    del ions["atoms"]["group_mask"]
    ions["atoms"].insert("group_mask", bad)
    with pytest.raises((RuntimeError, ValueError), match="group_mask"):
        measure().run(ions)


@needs_neighbor
@pytest.mark.parametrize("key", ["x", "charge"])
def test_run_requires_finite_inputs(ions, key):
    ions["atoms"][key][0] = np.nan
    with pytest.raises((RuntimeError, ValueError), match="finite"):
        measure().run(ions)


@needs_neighbor
def test_run_requires_periodicity(ions):
    ions.box = molpy.Box.cube(24.0, pbc=[True, True, False])
    with pytest.raises(RuntimeError, match="requires periodicity"):
        measure().run(ions)


def test_constructor_validates_screening():
    with pytest.raises(ValueError, match="screening"):
        atv.longrange.EwaldGroupGroup(0.3, 10.0, screening="other")


def test_set_observer_rejects_duplicate():
    sim = atv.Evaluate().set_observer(atv.longrange.EwaldGroupGroup(0.3, 10.0))
    with pytest.raises(ValueError, match="only once"):
        sim.set_observer(atv.longrange.EwaldGroupGroup(0.3, 10.0))


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(lambda: atv.md.QEq(3.0), marks=needs("ATV_BUILD_MD")),
        pytest.param(lambda: atv.semiempirical.GasteigerCharges(device="cpu"), marks=needs("ATV_BUILD_SEMIEMPIRICAL")),
    ],
)
def test_set_observer_requires_separate_charge_pass(factory):
    sim = atv.Evaluate().set_observer(atv.longrange.EwaldGroupGroup(0.3, 10.0))
    with pytest.raises(ValueError, match="separate"):
        sim.set_evaluator(factory())
    sim = atv.Evaluate().set_evaluator(factory())
    with pytest.raises(ValueError, match="separate"):
        sim.set_observer(atv.longrange.EwaldGroupGroup(0.3, 10.0))
