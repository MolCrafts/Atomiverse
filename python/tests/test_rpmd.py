"""Physical-mass bead initialization and continuation."""

from pathlib import Path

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


# Ceriotti et al., JCP 133, 124104 (2010), Eqs. 26-36. Two-bead analytic
# solution in LJ units (h = k_B = 1). Drift the sum and rotate the difference
# at 8 pi T between kicks from the K r^2 bonds. Only the centroid sees
# the slow bond. SplitMix64/Box-Muller seed 41 fixes the two sets of OU
# draws in mode, axis, atom order. Rows group fast, slow and combined forces, first without PILE, then with it.
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("case, fast, slow", [(0, 1, 0), (1, 0, 2), (2, 1, 2)])
def test_run_two_bead_analytic_step(enabled, case, fast, slow):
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

    cases = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/rpmd_pile.npy")
    pin = cases[3 * enabled + case]
    copies = [ring.bead(0), ring.bead(1), frame]
    for j, prefix in enumerate(("", "v", "f")):
        for copy, row in zip(copies, (2 * j, 2 * j + 1, 6 + j), strict=True):
            actual = np.concatenate([copy["atoms"][prefix + axis] for axis in "xyz"])
            np.testing.assert_allclose(actual, pin[row], rtol=1e-8, atol=0)
    energies = [copy.meta["energy"] for copy in copies]
    np.testing.assert_allclose([*energies, ring.potential, ring.spring, ring.kinetic], pin[9], rtol=1e-8, atol=0)
    assert ring.total_energy == pytest.approx(pin[9, 3:].sum(), rel=1e-8, abs=0)


@pytest.mark.parametrize("contracted", [1, 3, 5])
def test_local_pile_preserves_all_modes_across_blocks(contracted):
    def trajectory(seed, blocks):
        frame = pair(0.0)
        ring = atv.path.Pimd(5, 0.8, 0.002, steps_per_block=2, units="lj", mode="rpmd")
        ring.set_evaluator(atv.potentials.bond.Harmonic([1.0], [0.0]))
        ring.set_slow_evaluator(atv.potentials.bond.Harmonic([2.0], [0.0]), contracted)
        ring.set_local_pile(tau_centroid=0.04, seed=seed)
        assert (ring.tau_centroid, ring.pile_seed) == (0.04, seed)
        for count in blocks:
            ring.run(frame, n_blocks=count)
        assert ring.steps == 6
        with pytest.raises(RuntimeError, match="before the first run"):
            ring.set_local_pile(0.02)
        atoms = [ring.bead(b)["atoms"] for b in range(5)]
        x = np.stack([a["x"] for a in atoms])
        # Zero-rest harmonic slow forces keep exactly the lowest M modes.
        stretch = x[:, 1] - x[:, 0]
        spectrum = np.fft.rfft(stretch)
        spectrum[contracted // 2 + 1 :] = 0
        expected = 2 * stretch + 4 * np.fft.irfft(spectrum, n=5)
        np.testing.assert_allclose([a["fx"][0] for a in atoms], expected, rtol=1e-8, atol=0)
        assert abs(np.fft.rfft(x[:, 0])[-1]) > 1e-10
        return np.stack([a[prefix + axis] for a in atoms for prefix in ("", "v", "f") for axis in "xyz"])

    whole = trajectory(41, [3])
    np.testing.assert_array_equal(whole, trajectory(41, [0, 1, 0, 2]))
    assert not np.array_equal(whole, trajectory(42, [3]))


def test_local_pile_conditional_centroid_momentum():
    # Each bond conserves its own momentum, even under centroid contraction.
    # Thus the two OU half-steps give exact damping exp(-dt/tau) and variance
    # (1-exp(-2 dt/tau)) k_B T / (m1+m2) for each pair's centroid COM velocity.
    pairs = 4096
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for axis in "xyz":
        atoms.insert(axis, np.tile([0.0, 1.0], pairs))
        atoms.insert("v" + axis, np.tile([0.5, -0.1], pairs))
    atoms.insert("mass", np.tile([1.0, 2.0], pairs))
    atoms.insert("tag", np.arange(1, 2 * pairs + 1, dtype=np.int32))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    bonds.insert("atomi", np.arange(0, 2 * pairs, 2, dtype=np.uint32))
    bonds.insert("atomj", np.arange(1, 2 * pairs, 2, dtype=np.uint32))
    bonds.insert("type_id", np.zeros(pairs, np.uint32))
    frame["bonds"] = bonds
    ring = Rpmd(4, 0.8, 0.002, units="lj")
    ring.set_evaluator(atv.potentials.bond.Harmonic([1.0], [0.0]))
    ring.set_slow_evaluator(atv.potentials.bond.Harmonic([2.0], [0.0]), 1)
    ring.set_local_pile(0.04, seed=41)
    ring.run(frame, 1)
    velocities = np.stack([frame["atoms"]["v" + axis] for axis in "xyz"])
    com = (velocities[:, ::2] + 2 * velocities[:, 1::2]) / 3
    damping = np.exp(-0.002 / 0.04)
    variance = (1 - damping**2) * 0.8 / 3
    assert abs(com.mean() - damping * 0.1) <= 5 * np.sqrt(variance / com.size)
    assert abs(com.var(ddof=1) - variance) <= 5 * variance * np.sqrt(2 / (com.size - 1))


def skew_frame(q, tilt=3.0, image=None, reverse=False):
    f = molpy.Frame()
    f.meta["units_style"] = "lj"
    f.box = molpy.Box(molpy.core.Cell.matrix([[8.0, tilt, 1.0], [0.0, 8.0, 2.0], [0.0, 0.0, 8.0]]))
    a = molpy.Block()
    order = slice(None, None, -1 if reverse else 1)
    for axis, column, speed in zip("xyz", np.asarray(q, float).T, (3.0, 6.0, 1.0), strict=True):
        a.insert(axis, column[order].copy())
        a.insert("v" + axis, np.full(len(q), speed))
    a.insert("mass", np.arange(1, len(q) + 1, dtype=float)[order].copy())
    a.insert("tag", np.arange(11, 11 + len(q), dtype=np.int32)[order].copy())
    a.insert("type_id", np.ones(len(q), np.uint32))
    if image is not None:
        for axis, count in zip("xyz", image, strict=True):
            a.insert("i" + axis, np.full(len(q), count, np.int32))
    f["atoms"] = a
    return f


def check_wrapped(frame, position, images):
    a = frame["atoms"]
    np.testing.assert_array_equal(np.column_stack([a["i" + k] for k in "xyz"]), images)
    np.testing.assert_allclose(np.column_stack([a[k] for k in "xyz"]), position, rtol=1e-8, atol=0)


# Analytic two-bead pin in reduced units with h=kB=T=1. With the unique
# interacting image d = r1 + (3,8,0) - r0, u=|d|^-6, U=4u(u-1) and
# F0=24u(1-2u)d/|d|^2. The two copies are translated by s at t=0, so their
# forces agree. Velocity Verlet on the midpoint gives q,v,F0,U below at
# dt=.001 (masses 1,2), independently of any normal-mode transform.
# The last three entries are the cyclic spring, kinetic and total energies.
_CROSSING = {
    0: (
        [[5.0625, 8.76375, 3.215625], [2.9625, 1.36375, 3.615625]],
        [[3, 6, 1], [3, 6, 1]],
        [1.0347135646668963, 0.6898090431112639, 0.45987269540750947],
        -0.9775329573095568,
        9.715391832322338,
        138,
        145.76032591770323,
    ),
    2: (
        [
            [5.068502069403014, 8.775751379602008, 3.217625919734673],
            [2.968498965298493, 1.3757493101989955, 3.6176245401326637],
        ],
        [
            [3.002069354781447, 6.001379569854298, 1.0009197132361989],
            [2.998965322609276, 5.99931021507285, 0.9995401433819006],
        ],
        [1.0346171001795221, 0.6897447334530158, 0.4598298223020098],
        -0.9775382308569871,
        9.69086540813163,
        138.0245369711626,
        145.76032591758025,
    ),
    4: (
        [
            [5.074508277226189, 8.787755518150792, 3.219628678767195],
            [2.9744958613869055, 1.3877472409246037, 3.619623160616402],
        ],
        [
            [3.0041383236819548, 6.002758882454637, 1.0018392549697581],
            [2.997930838159022, 5.998620558772681, 0.9990803725151209],
        ],
        [1.0343276760647502, 0.6895517840431677, 0.4597011893621112],
        -0.9775540475659968,
        9.617533802558013,
        138.09790020978554,
        145.76032591721156,
    ),
}


@pytest.mark.parametrize("blocks, increments", [(False, (0, 2, 2)), (False, (4,)), (True, (0, 1, 1))])
def test_run_triclinic_crossing(blocks, increments):
    start = np.array([[5, 8.795, 3.2], [2.9, 1.395, 3.6]])
    s = np.array([0.125, -0.0625, 0.03125])
    f = skew_frame(start)
    ring = (
        atv.path.Pimd(2, 1.0, 0.001, steps_per_block=2, mode="rpmd", units="lj")
        if blocks
        else atv.path.Rpmd(2, 1.0, 0.001, units="lj")
    )
    ring.set_evaluator(atv.potentials.pair.LJCut(1.0, 1.0, 2.5, energy_shift=False))
    ring.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    ring.initialize([skew_frame(start), skew_frame(start + s, reverse=True)])
    step = 0
    for increment in increments:
        ring.run(f, increment)
        step += increment * (2 if blocks else 1)
        assert ring.steps == step
        q, v, force, energy, spring, kinetic, total = _CROSSING[step]
        # Both cyclic links contribute. The half-difference oscillates at 2 omega.
        omega = 4 * np.pi
        angle = 2 * omega * step * 0.001
        for sign, frame in ((-1, ring.bead(0)), (0, f), (1, ring.bead(1))):
            expected = q + sign * 0.5 * s * np.cos(angle)
            images = np.zeros((2, 3), dtype=int)
            if sign == -1 and step:
                images[0, 1] = 1
                expected[0] -= [3, 8, 0]
            check_wrapped(frame, expected, images)
            a = frame["atoms"]
            np.testing.assert_array_equal(a["tag"], [11, 12])
            speed = v - sign * omega * s * np.sin(angle)
            np.testing.assert_allclose(np.column_stack([a["v" + k] for k in "xyz"]), speed, rtol=1e-8, atol=0)
            np.testing.assert_allclose(
                np.column_stack([a["f" + k] for k in "xyz"]), [force, -np.array(force)], rtol=1e-8, atol=0
            )
            assert frame.meta["energy"] == pytest.approx(energy, rel=1e-8, abs=0)
        assert ring.potential == pytest.approx(2 * energy, rel=1e-8, abs=0)
        assert ring.spring == pytest.approx(spring, rel=1e-8, abs=0)
        assert ring.kinetic == pytest.approx(kinetic, rel=1e-8, abs=0)
        assert ring.total_energy == pytest.approx(total, rel=1e-8, abs=0)


# Single unit mass, T=1. For each Cartesian d the shortest link minimizes
# |d-Hn| over integral n. Both springs give S=(4 pi)^2 |link|^2.
@pytest.mark.parametrize(
    "tilt, delta, image, link",
    [
        (3, (5.25, 3.5, 0), None, (-2.75, 3.5, 0)),
        (83, (35.5, 3.5, 0), None, (0.5, -4.5, 0)),
        (3, (4 - 1e-6, 1, 0), None, (4 - 1e-6, 1, 0)),
        (3, (4 + 1e-6, 1, 0), None, (-4 + 1e-6, 1, 0)),
        (3, (5.25, 3.5, 0), (0, 0, 0), (5.25, 3.5, 0)),
        (3, (4, 1, 0), (0, 0, 0), (4, 1, 0)),
        (3, (5.25, 3.5, 0), (1, -1, 1), (11.25, -2.5, 8)),
        (3, (5.25, 3.5, 0), (-3, 2, -1), (-13.75, 17.5, -8)),
    ],
)
def test_run_triclinic_lift(tilt, delta, image, link):
    origin = np.array([1.5, 1.0, 1.0])
    f = skew_frame([origin], tilt)
    ring = atv.path.Rpmd(2, 1, 0.001, units="lj")
    ring.initialize(
        [skew_frame([origin], tilt, None if image is None else (0, 0, 0)), skew_frame([origin + delta], tilt, image)]
    )
    h = np.array([[8, tilt, 1], [0, 8, 2], [0, 0, 8]])
    for _ in range(2):
        ring.run(f, 0)
        assert ring.spring == pytest.approx((4 * np.pi) ** 2 * np.dot(link, link), rel=1e-8, abs=0)
        for frame, fraction in ((ring.bead(0), 0), (f, 0.5), (ring.bead(1), 1)):
            q = origin + fraction * np.array(link)
            n = np.floor(np.linalg.solve(h, q)).astype(int)
            check_wrapped(frame, [q - h @ n], [n])


@pytest.mark.parametrize("offsets", [[(4, 1)], [(2, 0.5), (4, 1)], [(3, 0), (6, 0)]])
def test_run_triclinic_requires_images_for_tie_or_winding(offsets):
    beads = [skew_frame([[1.5 + x, 1 + y, 1]]) for x, y in [(0, 0), *offsets]]
    ring = atv.path.Rpmd(len(beads), 1, 0.001, units="lj")
    ring.initialize(beads)
    with pytest.raises(ValueError, match="explicit images"):
        ring.run(beads[0].copy(), 0)


def test_initialize_triclinic_rejects_partial_images():
    f = skew_frame([[1.5, 1, 1]])
    other = f.copy()
    other["atoms"].insert("ix", np.zeros(1, np.int32))
    with pytest.raises(ValueError, match="all three images"):
        atv.path.Rpmd(2, 1, 0.001, units="lj").initialize([f, other])


def test_run_triclinic_requires_same_cell():
    f = skew_frame([[1.5, 1, 1]])
    other = skew_frame([[1.5, 1, 1]], tilt=3.1)
    ring = atv.path.Rpmd(2, 1, 0.001, units="lj")
    ring.initialize([f, other])
    with pytest.raises(ValueError, match="box"):
        ring.run(f, 0)


def test_run_triclinic_rejects_edited_cell_on_continuation():
    f = skew_frame([[1.5, 1, 1]])
    ring = atv.path.Rpmd(2, 1, 0.001, units="lj")
    ring.run(f, 0)
    f.box = skew_frame([[1.5, 1, 1]], tilt=3.1).box
    with pytest.raises(ValueError, match="unchanged"):
        ring.run(f, 1)
