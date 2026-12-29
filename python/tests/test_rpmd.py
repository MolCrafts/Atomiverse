"""Physical-mass bead initialization and continuation."""

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_MD", "ATV_BUILD_PATH")

import atomiverse as atv
from atomiverse import units
from atomiverse.neighbor import NeighborList
from atomiverse.path import Rpmd
from atomiverse.semiempirical import AM1


def pair(offset):
    f = molpy.Frame()
    f.meta["units_style"] = "lj"
    a = molpy.Block()
    for axis in "xyz":
        a.insert(axis, np.array([offset, 1.0 + offset]))
        a.insert("v" + axis, np.array([0.2, -0.1]))
    a.insert("mass", np.array([1.0, 2.0]))
    a.insert("tag", np.array([11, 7], np.int32))
    f["atoms"] = a
    b = molpy.Block()
    for key, x in zip(("atomi", "atomj", "type_id"), (0, 1, 0), strict=True):
        b.insert(key, np.array([x], np.uint32))
    f["bonds"] = b
    return f


def test_run_preserves_beads_and_cached_forces():
    drivers = [Rpmd(3, 0.8, 0.002, units="lj") for _ in range(2)]
    frames = [pair(0.0) for _ in drivers]
    for driver, f in zip(drivers, frames, strict=True):
        driver.set_evaluator(atv.potentials.bond.Harmonic([2.0], [1.0]))
        driver.initialize([pair(x) for x in (0.1, 0.2, 0.3)])
        driver.run(f, 0)
        np.testing.assert_allclose(f["atoms"]["x"], [0.2, 1.2])
        assert driver.potential == pytest.approx(6 * (np.sqrt(3) - 1) ** 2)
        assert driver.bead(0)["atoms"]["fx"][0] > 0
    drivers[0].run(frames[0], 5)
    drivers[1].run(frames[1], 2)
    drivers[1].run(frames[1], 3)
    for driver, f in zip(drivers, frames, strict=True):
        driver.run(f, 1)
        assert driver.steps == 6
    for b in range(3):
        a, c = [d.bead(b)["atoms"] for d in drivers]
        for prefix in ("", "v", "f"):
            for axis in "xyz":
                np.testing.assert_array_equal(a[prefix + axis], c[prefix + axis])


def test_run_rejects_replacement_and_mutation():
    f = pair(0.0)
    d = Rpmd(2, 1.0, 0.01, units="lj")
    d.run(f, 0)
    with pytest.raises(ValueError, match="unchanged"):
        d.run(f.copy(), 1)
    f["atoms"]["vx"][0] += 1
    with pytest.raises(ValueError, match="unchanged"):
        d.run(f, 1)


def test_run_rejects_mismatched_beads():
    f = pair(0.0)
    other = f.copy()
    other["atoms"]["mass"][1] = 3.0
    d = Rpmd(2, 1.0, 0.01, units="lj")
    d.initialize([f, other])
    with pytest.raises(ValueError, match="masses"):
        d.run(f, 0)


def test_bead_keeps_original_inputs_after_centroid_edits():
    f = pair(0.0)
    ring = Rpmd(2, 1.0, 0.01, units="lj")
    ring.run(f, 0)
    f["atoms"]["mass"][0] = 99.0
    f["atoms"]["tag"][0] = 42
    snapshot = ring.bead(0)
    assert snapshot["atoms"]["mass"][0] == 1.0
    assert snapshot["atoms"]["tag"][0] == 11
    snapshot["atoms"]["mass"][0] = 5.0
    assert ring.bead(0)["atoms"]["mass"][0] == 1.0


def test_run_uses_common_lj_reference():
    refs = [units.ReducedReference("Ar", 6.6335209e-26, 3.4e-10, energy) for energy in (1.654017e-21, 6.616068e-21)]
    frames = [pair(x) for x in (0.0, -0.2, 0.2)]
    springs = []
    for ref in refs:
        for f in frames:
            units.annotate(f, "lj", reference=ref)
        ring = Rpmd(2, 0.7, 0.001, units="lj")
        ring.initialize(frames[1:])
        ring.run(frames[0], 0)
        springs.append(ring.spring)
    assert springs[0] > 0
    assert springs[1] == pytest.approx(4 * springs[0], rel=1e-12)

    units.annotate(frames[0], "lj", reference=refs[0])
    with pytest.raises(ValueError, match="unchanged"):
        ring.run(frames[0], 0)
    other = Rpmd(2, 0.7, 0.001, units="lj")
    other.initialize(frames[1:])
    with pytest.raises(ValueError, match="reference"):
        other.run(frames[0], 0)


def test_production_blocks_cross_periodic_face():
    from atomiverse.path import Pimd

    f = pair(0.0)
    f.box = molpy.Box.ortho([8.0] * 3)
    a = f["atoms"]
    a.insert("type_id", np.ones(2, np.uint32))
    a["x"][:] = [7.9999, 1.1999]
    for axis in "yz":
        a[axis][:] = 2.0
    d = Pimd(4, 0.7, 0.001, steps_per_block=2, units="lj", mode="rpmd")
    d.set_evaluator(atv.potentials.pair.LJCut(1.0, 1.0, 2.5))
    d.set_neighbor(NeighborList(2.5, 0.3))
    d.run(f, n_blocks=0)
    assert f["atoms"]["fx"][0] == pytest.approx(24 * (1.2**-7 - 2 * 1.2**-13))
    d.run(f, 1)
    d.run(f, 2)
    assert d.steps == 6
    assert d.bead(0)["atoms"]["ix"][0] == 1
    assert 0 < d.bead(0)["atoms"]["x"][0] < 8.0
    assert d.spring == pytest.approx(0.0, abs=1e-20)


@pytest.mark.parametrize("positions", [(0, 4), (0, 3, 6)])
def test_initialize_requires_images_for_ties_and_winding(positions):
    beads = [pair(float(x)) for x in positions]
    for f in beads:
        f.box = molpy.Box.ortho([8.0] * 3)
        f["atoms"].insert("type_id", np.ones(2, np.uint32))
    ring = Rpmd(len(beads), 1.0, 0.001, units="lj")
    ring.set_evaluator(atv.potentials.pair.LJCut(1.0, 1.0, 2.5))
    ring.set_neighbor(NeighborList(2.5, 0.3))
    ring.initialize(beads)
    with pytest.raises(ValueError, match="explicit images"):
        ring.run(beads[0].copy(), 0)


@pytest.mark.parametrize("explicit", [False, True])
def test_run_periodic_free_ring_preserves_lift(explicit):
    beads = [pair(0.0), pair(0.0)]
    for i, f in enumerate(beads):
        f.box = molpy.Box.ortho([8.0] * 3)
        f["atoms"]["x"][0] = (7.9, 0.1)[i]
        if explicit:
            for key in ("ix", "iy", "iz"):
                f["atoms"].insert(key, np.zeros(2, np.int32))
    ring = Rpmd(2, 1.0, 0.001, units="lj")
    ring.initialize(beads)
    centroid = beads[0].copy()
    for _ in range(2):
        ring.run(centroid, 0)
        link = 7.8 if explicit else 0.2
        assert ring.spring == pytest.approx((4 * np.pi * link) ** 2, rel=1e-12)
        assert centroid["atoms"]["x"][0] == pytest.approx(4.0 if explicit else 0.0)
        assert ring.bead(1)["atoms"]["ix"][0] == (0 if explicit else 1)


@pytest.mark.parametrize("fast", [False, True])
def test_set_slow_evaluator_preserves_combined_kicks(fast):
    beads = [pair(0.0) for _ in range(4)]
    for i, bead in enumerate(beads):
        bead["atoms"]["x"][1] += i * 0.1
    rings = [Rpmd(4, 0.8, 0.002, units="lj") for _ in range(2)]
    frames = [pair(0.0) for _ in rings]
    for ring, f in zip(rings, frames, strict=True):
        ring.set_slow_evaluator(atv.potentials.bond.Harmonic([2.0], [0.0]), contracted_beads=1)
        if fast:
            ring.set_evaluator(atv.potentials.bond.Harmonic([1.0], [0.0]))
        ring.initialize(beads)
        ring.run(f, 0)
        energy = ring.potential
        ring.run(f, 0)
        assert ring.potential == energy
        assert ring.bead(0)["atoms"]["fx"][0] == pytest.approx(4 * 1.15 + 2 * fast)
    rings[0].run(frames[0], 5)
    rings[1].run(frames[1], 2)
    rings[1].run(frames[1], 3)
    for i in range(4):
        a, b = [ring.bead(i)["atoms"] for ring in rings]
        for prefix in ("", "v", "f"):
            for axis in "xyz":
                np.testing.assert_array_equal(a[prefix + axis], b[prefix + axis])


def test_pair_evaluator_requires_neighbor_list():
    f = pair(2.0)
    f.box = molpy.Box.ortho([8.0] * 3)
    f["atoms"].insert("type_id", np.ones(2, np.uint32))
    ring = Rpmd(2, 1.0, 0.001, units="lj")
    ring.set_evaluator(atv.potentials.pair.LJCut(1.0, 1.0, 2.5))
    with pytest.raises(RuntimeError, match="set_neighbor"):
        ring.run(f, 0)


def test_function_evaluator_matches_bond():
    def bond(frame):
        a = frame["atoms"]
        r = np.array([a[k][1] - a[k][0] for k in "xyz"])
        d = np.linalg.norm(r)
        frame.meta["energy"] = float(2 * (d - 1) ** 2)
        for key, value in zip(("fx", "fy", "fz"), 4 * (d - 1) * r / d, strict=True):
            a[key] = np.array([value, -value])

    potentials = []
    for evaluator in (atv.potentials.bond.Harmonic([2.0], [1.0]), bond):
        ring = Rpmd(3, 0.8, 0.002, units="lj")
        ring.set_evaluator(evaluator)
        ring.initialize([pair(x) for x in (0.1, 0.2, 0.3)])
        ring.run(pair(0.0), 20)
        potentials.append(ring.potential)
    assert potentials[1] == pytest.approx(potentials[0], rel=1e-12)


def hydrogen(shift=0.0):
    f = molpy.Frame()
    f.meta["units_style"] = "metal"
    f.box = molpy.Box.cube(30.0)
    a = molpy.Block()
    a.insert("x", np.array([0.0, 0.75 + shift]))
    for key in ("y", "z", "vx", "vy", "vz"):
        a.insert(key, np.zeros(2))
    a.insert("mass", np.full(2, 1.008))
    a.insert("atomic_number", np.ones(2, np.uint32))
    a.insert("tag", np.array([1, 2], np.int32))
    f["atoms"] = a
    return f


def test_electronic_method_needs_one_object_per_bead():
    ring = Rpmd(3, 300.0, 1e-4, units="metal")
    with pytest.raises(ValueError, match="one evaluator per bead"):
        ring.set_evaluator(AM1())
    with pytest.raises(ValueError, match="one evaluator per bead"):
        ring.set_evaluator([AM1()] * 2)
    method = AM1()
    with pytest.raises(ValueError, match="distinct"):
        ring.set_evaluator([method] * 3)

    def drift(steps):
        """Energy change over 5 fs from geometries off the minimum."""
        ring = Rpmd(3, 300.0, 5e-3 / steps, units="metal")
        ring.set_evaluator([AM1() for _ in range(3)])
        ring.initialize([hydrogen(x) for x in (0.0, 0.02, 0.04)])
        f = hydrogen()
        ring.run(f, 0)
        start = ring.total_energy
        ring.run(f, steps)
        assert ring.kinetic > 0.1  # eV
        return ring.total_energy - start

    # Second order in the time step.
    assert drift(50) / drift(100) == pytest.approx(4, rel=0.02)


@needs("ATV_BUILD_KSPACE")
def test_periodic_ring_sums_the_forces_of_every_term():
    import atomiverse as atv
    from atomiverse import Evaluate
    from atomiverse.longrange import CoulLong, KSpacePPPM

    f = pair(2.0)
    f.box = molpy.Box.ortho([5.0] * 3)
    f["atoms"]["x"][:] = [4.9, 1.0]
    f["atoms"].insert("type_id", np.ones(2, np.uint32))
    f["atoms"].insert("charge", np.array([1.0, -1.0]))
    ring, single = Rpmd(3, 1.0, 0.001, units="lj"), Evaluate(units="lj")
    for driver in (ring, single):
        driver.set_evaluator(atv.potentials.pair.LJCut(1.0, 1.0, 2.5))
        driver.set_evaluator(atv.potentials.bond.Harmonic([2.0], [1.0]))
        driver.set_evaluator(CoulLong(alpha=1.0, cutoff=2.5))
        driver.set_evaluator(KSpacePPPM(1.0, mesh=(16, 16, 16)))
        driver.set_neighbor(NeighborList(2.5, 0.2))
    ring.run(f, 0)
    single.run(f)
    assert ring.potential == pytest.approx(3 * f.meta["energy"], rel=1e-12)
    for axis in ("fx", "fy", "fz"):
        np.testing.assert_allclose(ring.bead(2)["atoms"][axis], f["atoms"][axis], rtol=0, atol=1e-11)
