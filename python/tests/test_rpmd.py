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


@needs("ATV_BUILD_SEMIEMPIRICAL")
def test_electronic_method_needs_one_object_per_bead():
    from atomiverse.semiempirical import AM1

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


# Ceriotti et al., JCP 133, 124104 (2010), Eqs. 26-36. Independent two-bead
# sum/difference solution in LJ units (h = k_B = 1): drift the sum, rotate
# the difference at 8 pi T. SplitMix64/Box-Muller seed 41 supplies the two
# OU draws per degree of freedom in mode, axis, atom order. Each K r^2 bond
# exerts opposite forces. The slow bond sees only the centroid.
@pytest.mark.parametrize(
    "enabled, fast, slow, q, v, force_first, energies, totals",
    [
        (
            False,
            1,
            0,
            [
                [
                    0.00048484095871538936,
                    0.9999192613302792,
                    0.00048484095871538936,
                    0.9999192613302792,
                    0.00048484095871538936,
                    0.9999192613302792,
                ],
                [
                    0.20032355904128457,
                    1.2996765386697204,
                    0.20032355904128457,
                    1.2996765386697204,
                    0.20032355904128457,
                    1.2996765386697204,
                ],
            ],
            [
                [
                    0.2848289606522598,
                    0.019245541615093998,
                    0.2848289606522598,
                    0.019245541615093998,
                    0.2848289606522598,
                    0.019245541615093998,
                ],
                [
                    0.12356861414774006,
                    -0.22344432901509395,
                    0.12356861414774006,
                    -0.22344432901509395,
                    0.12356861414774006,
                    -0.22344432901509395,
                ],
            ],
            [
                [1.9988688407431277, 1.9988688407431277, 1.9988688407431277],
                [2.1987059592568716, 2.1987059592568716, 2.1987059592568716],
            ],
            [2.996607481870331, 3.62573092145376],
            [6.6223384033240915, 66.59490755888197, 0.29548838596615107, 73.51273434817222],
        ),
        (
            False,
            0,
            2,
            [
                [
                    0.0004892409048185526,
                    0.9999170613572276,
                    0.0004892409048185526,
                    0.9999170613572276,
                    0.0004892409048185526,
                    0.9999170613572276,
                ],
                [
                    0.20032755909518143,
                    1.2996745386427717,
                    0.20032755909518143,
                    1.2996745386427717,
                    0.20032755909518143,
                    1.2996745386427717,
                ],
            ],
            [
                [
                    0.289227560570612,
                    0.017046241655917966,
                    0.289227560570612,
                    0.017046241655917966,
                    0.289227560570612,
                    0.017046241655917966,
                ],
                [
                    0.12756753862938802,
                    -0.22544379125591796,
                    0.12756753862938802,
                    -0.22544379125591796,
                    0.12756753862938802,
                    -0.22544379125591796,
                ],
            ],
            [
                [4.1975495999999985, 4.1975495999999985, 4.1975495999999985],
                [4.1975495999999985, 4.1975495999999985, 4.1975495999999985],
            ],
            [6.607283491672556, 6.607283491672556],
            [13.214566983345112, 66.59493178820934, 0.30323552016968275, 80.11273429172412],
        ),
        (
            False,
            1,
            2,
            [
                [
                    0.0004932409587153947,
                    0.9999150613302791,
                    0.0004932409587153947,
                    0.9999150613302791,
                    0.0004932409587153947,
                    0.9999150613302791,
                ],
                [
                    0.2003319590412846,
                    1.2996723386697202,
                    0.2003319590412846,
                    1.2996723386697202,
                    0.2003319590412846,
                    1.2996723386697202,
                ],
            ],
            [
                [
                    0.2932264598522599,
                    0.015046792015093999,
                    0.2932264598522599,
                    0.015046792015093999,
                    0.2932264598522599,
                    0.015046792015093999,
                ],
                [
                    0.13196611334774005,
                    -0.22764307861509397,
                    0.13196611334774005,
                    -0.22764307861509397,
                    0.13196611334774005,
                    -0.22764307861509397,
                ],
            ],
            [
                [6.196368040743126, 6.196368040743126, 6.196368040743126],
                [6.39620515925687, 6.39620515925687, 6.39620515925687],
            ],
            [9.603736083327686, 10.232851969068035],
            [19.83658805239572, 66.59490755888194, 0.3112385493183064, 86.74273416059596],
        ),
        (
            True,
            1,
            0,
            [
                [
                    0.0015964196010506194,
                    1.0006417404204286,
                    -0.000394508935916995,
                    1.000350019386847,
                    0.0007688345917011297,
                    0.9990139415484346,
                ],
                [
                    0.19912855460938175,
                    1.2991084250361231,
                    0.19928040478565495,
                    1.299113610858119,
                    0.19980360444315182,
                    1.2998366924914524,
                ],
            ],
            [
                [
                    1.0943062716665246,
                    0.5953217572939272,
                    0.16590877538488136,
                    0.3628621441421681,
                    0.3538855968508537,
                    -0.3349449881068403,
                ],
                [
                    -0.28597696891666624,
                    -0.5320668131733127,
                    -0.4274281908929515,
                    -0.4479642672036193,
                    0.16729454023222642,
                    -0.20895469985592147,
                ],
            ],
            [
                [1.998090641638756, 2.001489056645528, 1.9964902139134668],
                [2.199959740853483, 2.199666412144928, 2.200066176096601],
            ],
            [2.9960744575821057, 3.629661591324746],
            [6.625736048906852, 66.31632351763183, 1.9470602713450227, 74.88911983788371],
        ),
        (
            True,
            0,
            2,
            [
                [
                    0.0016008195471537631,
                    1.0006395404473771,
                    -0.00039010898981383177,
                    1.0003478194137956,
                    0.000773234537804293,
                    0.999011741575383,
                ],
                [
                    0.19913255466327862,
                    1.2991064250091748,
                    0.1992844048395518,
                    1.2991116108311702,
                    0.19980760449704868,
                    1.299834692464504,
                ],
            ],
            [
                [
                    1.098594535119237,
                    0.593177625567571,
                    0.17019677993075447,
                    0.3607181418692317,
                    0.3581739515445537,
                    -0.33708916545369033,
                ],
                [
                    -0.28207457974524025,
                    -0.5340180077590255,
                    -0.42352251439324173,
                    -0.4499171054534743,
                    0.17119538105698845,
                    -0.21090512026830244,
                ],
            ],
            [
                [4.198025182492239, 4.201130268790456, 4.1965311900100675],
                [4.198025182492239, 4.201130268790456, 4.1965311900100675],
            ],
            [6.610473124614209, 6.610473124614209],
            [13.220946249228419, 66.3163479131078, 1.9538933446044593, 81.49118750694068],
        ),
        (
            True,
            1,
            2,
            [
                [
                    0.0016048196010506248,
                    1.0006375404204286,
                    -0.0003861089359170094,
                    1.000345819386847,
                    0.0007772345917011349,
                    0.9990097415484347,
                ],
                [
                    0.19913695460938177,
                    1.2991042250361233,
                    0.19928880478565497,
                    1.2991094108581187,
                    0.1998120044431518,
                    1.2998324924914522,
                ],
            ],
            [
                [
                    1.102496899712853,
                    0.5912264432707629,
                    0.17410243185265442,
                    0.3587653159082817,
                    0.362074767791506,
                    -0.3390395735771665,
                ],
                [
                    -0.2777863408703373,
                    -0.536162127196477,
                    -0.41923453442517844,
                    -0.4520610954375059,
                    0.17548371117287873,
                    -0.21304928532624764,
                ],
            ],
            [
                [6.196065424130995, 6.202568925435984, 6.192971003923535],
                [6.397934523345722, 6.400746280935383, 6.396546966106669],
            ],
            [9.606392679604003, 10.23997220770419],
            [19.84636488730819, 66.31632351763179, 1.9607414437190704, 88.12342984865906],
        ),
    ],
)
def test_run_two_bead_analytic_step(enabled, fast, slow, q, v, force_first, energies, totals):
    frame, other = pair(0.0), pair(0.2)
    for axis in "xyz":
        other["atoms"][axis][1] = 1.3
    ring = Rpmd(2, 0.8, 0.002, units="lj")
    if enabled:
        ring.set_local_pile(0.04, seed=41)
    if fast:
        ring.set_evaluator(atv.potentials.bond.Harmonic([float(fast)], [0.0]))
    if slow:
        ring.set_slow_evaluator(atv.potentials.bond.Harmonic([float(slow)], [0.0]), 1)
    ring.initialize([frame, other])
    ring.run(frame, 1)
    copies = [ring.bead(0), ring.bead(1), frame]
    forces = np.array(force_first)[:, :, None] * [1, -1]
    for prefix, values in zip(("", "v", "f"), (q, v, forces), strict=True):
        expected = np.reshape(values, (2, 6))
        for copy, target in zip(copies, [*expected, expected.mean(axis=0)], strict=True):
            actual = np.concatenate([copy["atoms"][prefix + axis] for axis in "xyz"])
            np.testing.assert_allclose(actual, target, rtol=1e-8, atol=0)
    np.testing.assert_allclose(
        [copy.meta["energy"] for copy in copies], [*energies, np.mean(energies)], rtol=1e-8, atol=0
    )
    np.testing.assert_allclose(
        [ring.potential, ring.spring, ring.kinetic, ring.total_energy], totals, rtol=1e-8, atol=0
    )
