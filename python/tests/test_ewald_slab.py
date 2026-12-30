"""Direct Ewald with the charged slab correction, in eV and eV/Å."""

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp

needs_neighbor = pytest.mark.skipif(not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")

# LAMMPS 2025.7.22.4.0, metal, run 0 on the inputs below, neighbor 0.5 bin,
# dielectric 14.399645/14.399645478487878. Sum elong and tag-ordered forces
# (coul/long 10, pair_modify table 0 compute no, ewald, gewald .3,
# kmax/ewald 10 10 10*f, boundary p p f and slab f, or p p p without slab)
# with pe and forces from lepton/coul 10 "qi*qj*erfc(0.3*r)/r".
# Match the spherical cutoff with exp(-1.00001*(pi*10/(24*.3))**2).
ACCURACY = 5.389683775113719e-09
CHARGES = [1.0, -1.0, 0.75, -0.25]
PINS = {
    3: (
        -3.087216409765129,
        [
            [0.24661308353402236, 0.08610519088731974, 0.3392803455898512],
            [-0.16887386039255056, -0.034907788296145756, -0.38835568582181085],
            [-0.05316840984300025, -0.05228148139601366, 0.08276414693124735],
            [-0.02457081329847141, 0.001084078804840023, -0.0336888066992896],
        ],
    ),
    2: (
        -3.08723455851949,
        [
            [0.24661322415136197, 0.0861061496906822, 0.3392698658773976],
            [-0.1688741801157522, -0.03490759602010907, -0.38835120255859334],
            [-0.053168869214956, -0.0522823126240345, 0.08276714972616804],
            [-0.02457017482065405, 0.0010837589534619147, -0.033685813044970404],
        ],
    ),
    None: (
        -3.220383622845189,
        [
            [0.24664334473330746, 0.08697625787279788, 0.28084208174202807],
            [-0.16919507139828957, -0.0348725433016497, -0.307287152984923],
            [-0.05343632379428845, -0.052740988268020934, 0.030306289499192757],
            [-0.02401194954072909, 0.0006372736968731313, -0.0038612182562986473],
        ],
    ),
}


def ions(periodic_z=False, dz=0.0, charge=True):
    q = np.array(CHARGES)
    xyz = np.array([[2, 3, 5], [6, 4.5, 9], [12.5, 11, 8], [23, 5, 14]])
    xyz[:, 2] += dz
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(24.0, pbc=[True, True, periodic_z])
    atoms = molpy.Block()
    for axis, values in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, values.copy())
        atoms.insert("v" + axis, np.zeros(len(q)))
    if charge:
        atoms.insert("charge", q)
    atoms.insert("mass", np.ones(len(q)))
    atoms.insert("tag", np.arange(1, len(q) + 1, dtype=np.int32))
    atoms.insert("type_id", np.zeros(len(q), dtype=np.uint64))
    frame["atoms"] = atoms
    return frame


def install(sim, reciprocal):
    sim.set_neighbor(atv.neighbor.NeighborList(10.0, 0.5))
    sim.set_evaluator(atv.longrange.CoulLong(0.3, 10.0))
    sim.set_evaluator(reciprocal)


def check_pin(frame, factor):
    energy, forces = PINS[factor]
    assert frame.meta["energy"] == pytest.approx(energy, rel=1e-8, abs=0)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    result = np.column_stack([atoms["f" + axis] for axis in "xyz"])[order]
    np.testing.assert_allclose(result, forces, rtol=1e-8, atol=0)
    np.testing.assert_array_equal(frame.box.matrix, np.eye(3) * 24.0)
    np.testing.assert_array_equal(frame.box.pbc, [True, True, factor is None])


@needs_neighbor
@pytest.mark.parametrize("factor", [2, 3])
def test_evaluate_run_matches_direct_sum(factor):
    frame = ions(dz=2.5)
    sim = atv.Evaluate(units="metal")
    install(sim, atv.longrange.KSpaceEwald(0.3, ACCURACY, slab_factor=factor))
    sim.run(frame)
    check_pin(frame, factor)


@pytest.mark.parametrize("bad", [1.0, np.nan])
def test_set_slab_factor_rejects_invalid_padding(bad):
    with pytest.raises(ValueError, match="slab factor"):
        atv.longrange.KSpaceEwald(0.3, slab_factor=bad)
    reciprocal = atv.longrange.KSpaceEwald(0.3, slab_factor=2.0)
    with pytest.raises(ValueError, match="slab factor"):
        reciprocal.set_slab_factor(bad)
    assert reciprocal.slab_factor == 2.0


def test_slab_factor_is_keyword_only_and_read_only():
    with pytest.raises(TypeError):
        atv.longrange.KSpaceEwald(0.3, ACCURACY, 3.0)
    reciprocal = atv.longrange.KSpaceEwald(0.3)
    assert reciprocal.slab_factor is None
    with pytest.raises(AttributeError):
        reciprocal.slab_factor = 3.0


@needs_neighbor
def test_set_evaluator_copies_padding_before_reset():
    reciprocal = atv.longrange.KSpaceEwald(0.3, ACCURACY)
    reciprocal.set_slab_factor(3.0)
    slab = atv.Evaluate(units="metal")
    install(slab, reciprocal)
    reciprocal.set_slab_factor(None)
    assert reciprocal.slab_factor is None
    frame = ions()
    slab.run(frame)
    check_pin(frame, 3)
    bulk = atv.Evaluate(units="metal")
    install(bulk, reciprocal)
    frame = ions(periodic_z=True)
    bulk.run(frame)
    check_pin(frame, None)


@needs_neighbor
def test_evaluate_run_refuses_open_axis_without_slab_or_wall():
    frame = ions()
    sim = atv.Evaluate(units="metal")
    install(sim, atv.longrange.KSpaceEwald(0.3))
    with pytest.raises(RuntimeError, match="requires periodicity"):
        sim.run(frame)


@needs_neighbor
def test_evaluate_run_refuses_open_in_plane_axis():
    frame = ions()
    frame.box = molpy.Box.cube(24.0, pbc=[False, True, False])
    sim = atv.Evaluate(units="metal")
    install(sim, atv.longrange.KSpaceEwald(0.3, slab_factor=3.0))
    with pytest.raises(RuntimeError, match="requires periodicity"):
        sim.run(frame)


@needs_neighbor
def test_evaluate_run_refuses_periodic_z_in_slab():
    sim = atv.Evaluate(units="metal")
    install(sim, atv.longrange.KSpaceEwald(0.3, slab_factor=3.0))
    with pytest.raises(ValueError, match="open z"):
        sim.run(ions(periodic_z=True))


@needs_neighbor
def test_evaluate_run_refuses_tilt_in_slab():
    frame = ions()
    frame.box = molpy.Box([[24, 1, 0], [0, 24, 0], [0, 0, 24]], pbc=[True, True, False])
    sim = atv.Evaluate(units="metal")
    install(sim, atv.longrange.KSpaceEwald(0.3, slab_factor=3.0))
    with pytest.raises(ValueError, match="orthorhombic"):
        sim.run(frame)


@needs_neighbor
def test_evaluate_run_requires_charge_in_slab():
    sim = atv.Evaluate(units="metal")
    install(sim, atv.longrange.KSpaceEwald(0.3, slab_factor=3.0))
    with pytest.raises(RuntimeError, match="charge"):
        sim.run(ions(charge=False))


@needs("ATV_BUILD_MINIMIZER")
def test_minimize_set_evaluator_refuses_slab():
    with pytest.raises(ValueError, match="Slab Ewald"):
        atv.minimizer.Minimize(units="metal").set_evaluator(atv.longrange.KSpaceEwald(0.3, slab_factor=3.0))


@needs("ATV_BUILD_VIB")
def test_hessian_set_evaluator_refuses_slab():
    with pytest.raises(ValueError, match="Slab Ewald"):
        atv.vibration.Hessian().set_evaluator(atv.longrange.KSpaceEwald(0.3, slab_factor=3.0))
