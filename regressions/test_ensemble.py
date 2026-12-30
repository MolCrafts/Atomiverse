"""A sampler draws the distribution of its ensemble, which is known exactly.

Every row compares the mean and, where it is known, the variance of one
observable. All in reduced units with k_B = 1 and T = 1 unless the row says otherwise.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import atomiverse as atv
import catalog
import numpy as np
from catalog import Case, cases
from systems import System, argon

BLOCKS = 40
KB = 8.617333262e-5  # [eV/K]


def _gas(n, length):
    rng = np.random.default_rng(17)
    return System(np.full(n, 18), rng.uniform(0, length, (n, 3)), np.eye(3) * length, "lj", types=np.ones(n)).frame()


def _kinetic_energy(frame, group=None):
    """Of all motion, or of the motion in a group of tags about its centre of mass."""
    atoms = frame["atoms"]
    mass = np.asarray(atoms["mass"])[:, None]
    v = np.column_stack([atoms["v" + k] for k in "xyz"])
    if group is not None:
        rows = np.isin(atoms["tag"], group)
        mass, v = mass[rows], v[rows]
        v = v - (mass * v).sum(axis=0) / mass.sum()
    return 0.5 * np.sum(mass * v**2)


def _kinetic(thermostat):
    """Kinetic energy under a thermostat."""

    def samples():
        frame = _gas(16, 8.0)
        driver = atv.md.MD(units="lj")
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.002))
        driver.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
        driver.set_evaluator(atv.potentials.pair.LJCut(0.0, 1.0, 2.5))
        driver.set_observer(atv.md.InitVelocity(1.0, 5))
        driver.set_thermostat(thermostat())
        driver.enable_profiling("off")
        driver.run(frame, 500)
        while True:
            driver.run(frame, 25)
            yield _kinetic_energy(frame)

    return samples


def _dense_argon():
    """Kinetic energy in units of k_B T. A Nose-Hoover chain needs collisions to forget its start."""
    frame, temperature, dt = argon(3).frame(), 300.0, 0.004
    driver = atv.md.MD(units="metal")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(dt))
    driver.set_neighbor(atv.neighbor.NeighborList(3.8, 0.5))
    driver.set_evaluator(atv.potentials.pair.LJCut(0.0104, 3.4, 3.8))
    driver.set_observer(atv.md.InitVelocity(temperature, 5))
    driver.set_thermostat(atv.md.thermostat.NoseHoover(temperature, 0.1, dt))
    driver.enable_profiling("off")
    driver.run(frame, 2000)
    while True:
        driver.run(frame, 25)
        yield 1.0364269e-4 * _kinetic_energy(frame) / (KB * temperature)


def _rigid_group():
    """Kinetic energy of 8 rigid pairs next to 16 atoms with a thermostat of their own."""
    rng = np.random.default_rng(17)
    turns = rng.normal(size=(8, 3))
    first = rng.uniform(0, 8, (8, 3))
    pairs = np.stack([first, first + turns / np.linalg.norm(turns, axis=1)[:, None]], axis=1).reshape(-1, 3)
    bonds = np.arange(16).reshape(8, 2)
    xyz = np.vstack([pairs, rng.uniform(0, 8, (16, 3))])
    frame = System(
        np.full(32, 18), xyz, np.eye(3) * 8.0, "lj", types=np.repeat([1, 2], 16), topology={"bonds": bonds}
    ).frame()
    driver = atv.md.MD(units="lj")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(0.002))
    driver.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    driver.set_evaluator(atv.potentials.pair.LJCut(0.0, 1.0, 2.5))
    rigid = atv.md.FixShake(0.002, tolerance=1e-10)
    rigid.constrain_bond(1, 1.0)
    driver.set_observer(rigid)
    driver.set_observer(atv.md.InitVelocity(1.0, 5))
    driver.set_thermostat(atv.md.thermostat.CSVR(1.0, 0.02, 0.002, 7, types=[1], bias="com"))
    driver.set_thermostat(atv.md.thermostat.CSVR(3.0, 0.02, 0.002, 8, types=[2], bias="com"))
    driver.enable_profiling("off")
    driver.run(frame, 500)
    while True:
        driver.run(frame, 25)
        yield _kinetic_energy(frame, np.arange(1, 17))


def _pair_on_a_spring():
    """U = r^2 between two atoms."""
    return System(
        np.array([18, 18]),
        np.array([[9.0, 9, 9], [9.5, 9, 9]]),
        np.eye(3) * 20,
        "lj",
        topology={"bonds": np.array([[0, 1]])},
    ).frame()


def _rigid_dimer():
    """Independent uniform centre and isotropic unit bond each contribute U(0,1)."""
    frame = _pair_on_a_spring()
    mc = atv.montecarlo
    chain = mc.MC(1.0, 23, units="lj")
    chain.set_mover(mc.MoveSelector().add(mc.RigidTranslateMove(10.0), 1).add(mc.RigidRotateMove(np.pi), 1))
    chain.set_evaluator(atv.potentials.bond.Harmonic([0.0, 1.0], [0.0, 0.0]))
    chain.run(frame, 100)
    while True:
        chain.run(frame, 20)
        x, y = frame["atoms"]["x"]
        dx = (y - x + 10) % 20 - 10
        yield (x + dx / 2) % 20 / 20 + (1 + dx / 0.5) / 2


def _spring():
    """Potential energy of two atoms on a spring, U = r^2."""
    frame = _pair_on_a_spring()
    chain = atv.montecarlo.MC(1.0, 23, units="lj")
    chain.set_mover(atv.montecarlo.TranslateMove(1.0))
    chain.set_evaluator(atv.potentials.bond.Harmonic([0.0, 1.0], [0.0, 0.0]))
    while True:
        chain.run(frame, 20)
        yield frame.meta["energy"]


def _interphase_rotation():
    """By exchange symmetry half of the accepted moves select the loop."""
    strand = np.array([[4, 4, 4], [5, 4, 4], [5, 5, 4.125], [6, 5, 4], [6, 6, 4], [6, 6, 5], [7, 6, 5], [7, 7, 5]])
    labels = np.array([1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 2, 2], dtype=np.uint64)
    starts = np.r_[0:7, 8:15]
    system = System(
        np.full(16, 18),
        np.vstack((strand, strand + 10)),
        np.eye(3) * 30,
        "lj",
        columns={"group_mask": labels},
        topology={"bonds": np.column_stack((starts, starts + 1))},
    )
    seed = 0
    while True:
        for _ in range(100):
            seed += 1
            frame = system.frame()
            chain = atv.montecarlo.MC(1.0, seed, units="lj")
            chain.set_mover(atv.montecarlo.InterphaseRotationMove(0.35))
            chain.set_evaluator(atv.potentials.bond.Harmonic([0.0, 0.75], [0.0, 1.0]))
            chain.run(frame, 1)
            xyz = np.column_stack([frame["atoms"][k] for k in "xyz"])
            changed = np.any(xyz != system.xyz, axis=1)
            assert not changed[labels != 0].any()
            moved = changed.reshape(2, 8).any(axis=1)
            assert moved.sum() == chain.accepts("displace")
            if moved.any():
                yield float(moved[0])
                break
        else:
            raise AssertionError("No mobile segment moved in 100 independent proposals")


def _diffusion():
    """The same spring under Brownian motion. The step lowers the stiffness by 2 D dt = 0.5 %."""
    frame = _pair_on_a_spring()
    driver = atv.md.MD(units="lj")
    driver.set_integrator(atv.md.integrator.Brownian(0.0025, 1.0, temperature=1.0, seed=37))
    driver.set_evaluator(atv.potentials.bond.Harmonic([0.0, 1.0], [0.0, 0.0]))
    driver.enable_profiling("off")
    while True:
        driver.run(frame, 100)
        yield frame.meta["energy"]


def _brownian_drift():
    """One block per fresh trajectory. Scale x by its diffusion width, leaving the drift."""
    xyz = (2 * np.indices((16, 16, 16)).reshape(3, -1).T + 1).astype(float)
    system = System(np.full(len(xyz), 18), xyz, np.eye(3) * 32, "lj", columns={"charge": np.ones(len(xyz))})
    seed = 2**48 + 271828
    while True:
        seed += 1009
        frame = system.frame()
        driver = atv.md.MD(device="cpu", units="lj")
        driver.set_integrator(atv.md.integrator.Brownian(0.01, 0.125, temperature=1.25, seed=seed))
        driver.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
        driver.set_evaluator(atv.potentials.pair.LJCut(0.0, 1.0, 2.5))
        driver.set_evaluator(atv.md.FixEfield(5.0, 0.0, 0.0))
        driver.run(frame, 8)
        atoms = frame["atoms"]
        # D F t / T = 0.04 and 2 D t = 0.02. A stronger field resolves the mean to within 5%.
        yield from (atoms["x"] + 32 * atoms["ix"] - xyz[:, 0]) / np.sqrt(0.02)


def _open_gas():
    """Number of argon atoms of an ideal gas at a given chemical potential."""
    temperature, volume, mass = 120.0, 8000.0, 39.948
    frame = _gas(20, volume ** (1 / 3))
    frame.meta["units_style"] = "metal"
    wavelength = 4.135667696e-3 / np.sqrt(2 * np.pi * mass * 1.0364269e-4 * KB * temperature)  # h [eV ps]
    chain = atv.montecarlo.GCMC(
        temperature, KB * temperature * np.log(20 / volume * wavelength**3), mass, 29, units="metal"
    )
    chain.set_mover(atv.montecarlo.InsertDeleteMove(1, 18, mass))
    chain.set_evaluator(atv.potentials.pair.LJCut(0.0, 1.0, 5.0))
    chain.set_neighbor(atv.neighbor.NeighborList(5.0, 0.5))
    while True:
        chain.run(frame, 40)
        yield len(frame["atoms"]["x"])


def _mixture_gas():
    """Ideal guest counts are Poisson(zV) independent of the fixed host population."""
    frame = System(
        np.full(8, 18), np.indices((2, 2, 2)).reshape(3, -1).T * 4.0, 8 * np.eye(3), "lj", types=np.ones(8)
    ).frame()
    mass = frame["atoms"]["mass"][0]
    wavelength = 1 / np.sqrt(2 * np.pi * mass)
    chain = atv.montecarlo.GCMC(1, np.log(4 * wavelength**3 / 8**3), mass, 29, units="lj")
    chain.set_mover(atv.montecarlo.InsertDeleteMove(2, 18, mass, allow_hosts=True))
    chain.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    chain.set_evaluator(atv.potentials.pair.LJCut(0, 1, 2.5))
    chain.run(frame, 500)
    while True:
        chain.run(frame, 20)
        yield np.count_nonzero(np.asarray(frame["atoms"]["type_id"]) == 2)


def _barostat():
    """Volume of an ideal gas in units of k_B T / P, at a pressure in atm.

    The extended system conserves the total momentum. Its mean volume is N - 1/N, not N: 0.1 % here.
    """
    count, temperature, pressure, dt = 32, 300.0, 200.0, 5.0
    unit = 1.987204259e-3 * 68568.415 * temperature / pressure  # k_B in kcal/mol/K, one kcal/mol/Å³ in atm
    frame = _gas(count, (count * unit) ** (1 / 3))
    frame.meta["units_style"] = "real"
    driver = atv.md.MD(units="real")
    driver.set_integrator(atv.md.integrator.NoseHooverNH(temperature, 50.0, pressure, 100.0, dt))
    driver.set_neighbor(atv.neighbor.NeighborList(1.0, 0.5))
    driver.set_evaluator(atv.potentials.pair.LJCut(0.0, 1.0, 1.0))
    driver.set_observer(atv.md.InitVelocity(temperature, 7))
    driver.enable_profiling("off")
    driver.run(frame, 2000)
    while True:
        driver.run(frame, 25)
        yield frame.box.volume() / unit


def _configurational():
    """|dU/dR|^2 and k_B T times the Laplacian of U have equal means: 1 plus their difference, scaled."""
    frame, temperature = argon(3).frame(), 300.0
    observer = atv.md.ConfigurationalTemperature()
    driver = atv.md.MD(units="metal")
    driver.set_integrator(
        atv.md.integrator.GearPC(0.002, atv.md.thermostat.ConfigurationalThermostat(temperature, 1e-3))
    )
    driver.set_neighbor(atv.neighbor.NeighborList(4.8, 0.4))
    driver.set_evaluator(atv.potentials.pair.Born([0], [0], [0.02], [0.35], [3.4], [0.0], [0.0], 4.8))
    driver.set_observer(atv.md.InitVelocity(temperature, 5))
    driver.set_observer(observer)
    driver.enable_profiling("off")
    driver.run(frame, 4000)
    scale = KB * temperature * observer.laplacian
    while True:
        driver.run(frame, 25)
        yield 1 + (observer.force_sq - KB * temperature * observer.laplacian) / scale


RING = 8  # beads
_MODES = 1 / np.sin(np.pi * np.arange(1, RING) / RING) ** 2


def _ring_polymer():
    """Mean square radius of 16 free rings, in units of its exact mean."""
    frame, hbar, mass = _gas(16, 8.0), 1 / (2 * np.pi), 39.948  # h = 1 in reduced units
    polymer = atv.path.Pimd(RING, 1.0, 0.02, 40, seed=41, units="lj")
    polymer.set_local_pile(0.1)
    exact = 3 * hbar**2 / (4 * mass * RING**2) * _MODES.sum()
    while True:
        polymer.run(frame, 1)
        yield polymer.radius_of_gyration_sq() / exact


def _rpmd_pile():
    """Normalized pair COM kinetic energies follow chi-square(3) / 3 in both centroid and Nyquist modes."""
    count = 32
    xyz = np.tile([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], (count, 1))
    frame = System(
        np.tile([1, 8], count), xyz, units="lj", topology={"bonds": np.arange(2 * count).reshape(count, 2)}
    ).frame()
    mass = np.array(frame["atoms"]["mass"]).reshape(count, 2)
    ring = atv.path.Rpmd(RING, 1.0, 0.005, units="lj")
    ring.set_evaluator(atv.potentials.bond.Harmonic([0.0, 1.0], [0.0, 0.0]))
    ring.set_slow_evaluator(atv.potentials.bond.Harmonic([0.0, 2.0], [0.0, 0.0]), 1)
    ring.set_local_pile(0.02, seed=41)
    ring.run(frame, 100)
    # Bond forces cancel within each pair. Alternating signs select the Nyquist
    # mode, which the one-bead contraction omits.
    signs = (-1.0) ** np.arange(RING)
    while True:
        ring.run(frame, 20)
        atoms = [frame["atoms"], *(ring.bead(b)["atoms"] for b in range(RING))]
        v = np.array([[a["v" + axis] for axis in "xyz"] for a in atoms])
        centroid = v[0]
        nyquist = (v[1:] * signs[:, None, None]).mean(axis=0)
        for mode in (centroid, nyquist):
            momentum = (mode.reshape(3, count, 2) * mass).sum(axis=2)
            yield from (momentum**2).sum(axis=0) / (3 * mass.sum(axis=1))


STIFFNESS = 5.0
_STRETCH = np.linspace(-1, 5, 60001)
_WEIGHT = (1 + _STRETCH) ** 2 * np.exp(-STIFFNESS * _STRETCH**2)
_BOND = [np.average((STIFFNESS * _STRETCH**2) ** power, weights=_WEIGHT) for power in (1, 2)]


def _exchange():
    """Bond energies of a chain in the coldest of two exchanging replicas. The bonds of a chain are independent."""
    count, seed = 16, 0
    rng = np.random.default_rng(1)
    steps = rng.normal(size=(count, 3))
    xyz = 20 + np.cumsum(np.vstack([np.zeros(3), steps / np.linalg.norm(steps, axis=1)[:, None]]), axis=0)
    bonds = np.column_stack([np.arange(count), np.arange(1, count + 1)])
    frame = System(np.full(count + 1, 18), xyz, np.eye(3) * 60, "lj", topology={"bonds": bonds}).frame()
    while True:
        seed += 1
        ladder = atv.md.Remd(
            [1.0, 1.5], 0.1, 20, seed, 0.5, units="lj"
        )  # every run starts both replicas from the frame
        ladder.set_evaluator(atv.potentials.bond.Harmonic([0.0, STIFFNESS], [0.0, 1.0]))
        ladder.run(frame, 50)
        arms = np.diff(np.column_stack([frame["atoms"][k] for k in "xyz"]), axis=0)
        yield from STIFFNESS * (np.linalg.norm(arms - 60 * np.round(arms / 60), axis=1) - 1) ** 2


# Type 0 beside the probe costs one k_B T more than type 1.
_IDENTITY_P = 1 / (1 + np.exp(1.0))


def _identity_exchange():
    """Only the closer terminal is within the probe cutoff, at the LJ minimum."""
    xyz = np.array([[4, 5, 5], [5, 6, 5], [5, 5, 5], [5, 5, 6], [6, 5, 6], [5, 4, 5], [4 - 2 ** (1 / 6), 5, 5]])
    topology = {
        "bonds": [[0, 2], [1, 2], [2, 3], [3, 4], [2, 5]],
        "angles": [[0, 2, 1], [0, 2, 3], [1, 2, 3]],
        "dihedrals": [[0, 2, 3, 4], [1, 2, 3, 4]],
        "impropers": [[0, 2, 3, 5], [1, 2, 3, 5]],
    }
    frame = System(np.full(7, 18), xyz, np.eye(3) * 10, "lj", types=[0, 1, 3, 3, 3, 3, 2], topology=topology).frame()
    chain = atv.montecarlo.MC(1.0, 42, units="lj")
    chain.set_mover(atv.montecarlo.AtomIdentityExchangeMove(pairs=[(1, 2)]))
    p = atv.potentials
    chain.set_evaluator(p.bond.Harmonic([0, 1], [1, 1]))
    chain.set_evaluator(p.angle.Harmonic([0, 1], [1, 1]))
    chain.set_evaluator(p.dihedral.Charmm([0, 1], [1, 3], [0, 0.37]))
    chain.set_evaluator(p.improper.Cvff([0, 1], [1, -1], [1, 2]))
    coeff = [p.pair.LJTypeCoeff(0, 2, 1, 1), p.pair.LJTypeCoeff(1, 2, 2, 1)]
    chain.set_evaluator(p.pair.LJCut(coeff, 1.5, energy_shift=False))
    chain.set_neighbor(atv.neighbor.NeighborList(1.5, 0.3))
    while True:
        chain.run(frame, 1)
        yield frame["atoms"]["x"][0] == 4


def _composite_exchange():
    """Cold kinetic energy of a bound LJ dimer with the three COM modes removed."""
    xyz = np.array([[5.4, 6, 6], [6.6, 6, 6]])
    frame = System(np.full(2, 18), xyz, np.eye(3) * 12, "lj", topology={"bonds": np.array([[0, 1]])}).frame()
    ladder = atv.md.Remd([1.0, 1.5], 0.01, 10, 7, 0.02, units="lj")
    ladder.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    ladder.set_evaluator(atv.potentials.pair.LJCut(1.0, 1.0, 2.5, s12=0.5))
    ladder.set_evaluator(atv.potentials.bond.Harmonic([0.0, STIFFNESS], [0.0, 1.0]))
    ladder.run(frame, 50)
    while True:
        ladder.run(frame, 1, continue_run=True)
        yield frame.meta["kinetic"]


def _gibbs():
    """Ideal gas in fixed volumes 512 and 1024. N_A follows Binomial(6, 1/3)."""
    a, b = _gas(3, 8.0), _gas(3, 1024.0 ** (1 / 3))
    b["atoms"].insert("tag", np.arange(4, 7, dtype=np.int32))
    chain = atv.montecarlo.Gibbs(1.0, 19, units="lj")
    for box in (0, 1):
        chain.set_neighbor(box, atv.neighbor.NeighborList(2.5, 0.3))
        chain.set_evaluator(box, atv.potentials.pair.LJCut(0.0, 1.0, 2.5))
    a, b = chain.run(a, b, 200)
    while True:
        a, b = chain.run(a, b, 5)
        yield len(a["atoms"]["tag"])


def _gibbs_volume():
    """At fixed counts, the ideal-gas volume fraction has law Beta(4 + 1, 8 + 1)."""
    a, b = _gas(4, 8.0), _gas(8, 1024.0 ** (1 / 3))
    b["atoms"].insert("tag", np.arange(5, 13, dtype=np.int32))
    total = 1536.0
    chain = atv.montecarlo.Gibbs(1.0, 19, units="lj", dv_max=0.3 * total, volume_probability=1.0)
    for box in (0, 1):
        chain.set_neighbor(box, atv.neighbor.NeighborList(1.0, 0.1))
        chain.set_evaluator(box, atv.potentials.pair.LJCut(0.0, 1.0, 1.0))
    a, b = chain.run(a, b, 200)
    while True:
        a, b = chain.run(a, b, 5)
        assert (len(a["atoms"]["tag"]), len(b["atoms"]["tag"])) == (4, 8)
        assert abs(a.box.volume() + b.box.volume() - total) <= 1e-8 * total
        yield a.box.volume() / total


def _semigrand():
    """Independent labels at Δμ = ln 3 have binomial B counts with p = 3/4."""
    n = 16
    frame = _gas(n, 8.0)
    chain = atv.montecarlo.MC(seed=7, units="lj")
    chain.set_semigrand(1.0, np.log(3.0))
    chain.set_mover(atv.montecarlo.TransmutationMove(1, 2))
    chain.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    chain.set_evaluator(atv.potentials.pair.LJCut(0.0, 1.0, 2.5))
    chain.run(frame, 30 * n)
    while True:
        chain.run(frame, 4 * n)
        yield np.mean(np.asarray(frame["atoms"]["type_id"]) == 2)


def _soft_box():
    """Volume of an ideal gas at P = 0.1."""
    frame = _gas(10, 5.0)
    chain = atv.montecarlo.NptMC(1.0, 0.1, 31, units="lj")
    chain.set_mover(atv.montecarlo.VolumeMove(60.0))
    chain.set_evaluator(atv.potentials.pair.LJCut(0.0, 1.0, 1.0))
    chain.set_neighbor(atv.neighbor.NeighborList(1.0, 0.1))
    while True:
        chain.run(frame, 10)
        yield chain.current_volume()


def _interphase():
    """Probability that the first labelled P is bonded to the second Q."""
    path = np.array(
        [
            [0, 0, 1],
            [0, 0, 0],
            [5 / 12, 0.909059342886309, 0],
            [13 / 12, 0.60349317721024, -0.679841800678349],
            [1.5, 0, 0],
            [3.5, 0, 1],
        ]
    )
    chains = np.arange(12).reshape(2, 6)
    topology = {
        name: np.lib.stride_tricks.sliding_window_view(chains, width, axis=1).reshape(-1, width)
        for name, width in (("bonds", 2), ("angles", 3))
    }
    frame = System(
        np.ones(12, dtype=int),
        8 + np.vstack([path, path - [0.3, 0, 0]]),
        30 * np.eye(3),
        "lj",
        columns={"group_mask": np.tile(np.array([0, 0, 1, 2, 0, 0], dtype=np.uint64), 2)},
        topology=topology,
    ).frame()
    mc = atv.montecarlo.MC(1.0, 42, units="lj")
    mc.set_neighbor(atv.neighbor.NeighborList(0.5, 0.1))
    mc.set_evaluator(atv.potentials.bond.Harmonic([0.0, 0.5], [0.0, 0.0]))
    mc.set_evaluator(atv.potentials.angle.Harmonic([0.0, 1.0], [0.0, np.pi / 2]))
    mc.set_mover(atv.montecarlo.InterchainBridgeMove(0.5, np.pi / 2))
    while True:
        mc.run(frame, 1)
        bonds = frame["bonds"]
        yield float(any({i, j} == {2, 9} for i, j in zip(bonds["atomi"], bonds["atomj"], strict=True)))


@dataclass(frozen=True)
class Sampler(Case):
    name: str
    samples: Callable[[], Iterator[float]]
    mean: float
    variance: float | None  # None: not known
    needs: tuple[str, ...]
    length: int = 250  # samples in a block


_MC, _MD, _PATH = "ATV_BUILD_MC", "ATV_BUILD_MD", "ATV_BUILD_PATH"
FREE = 3 * 16 / 2  # half the degrees of freedom
ROWS = [
    Sampler("langevin", _kinetic(lambda: atv.md.thermostat.Langevin(1.0, 1.0, 0.02, 0.002, 7)), FREE, FREE, (_MD,)),
    # CSVR keeps the net momentum at zero: three degrees of freedom less.
    Sampler("csvr", _kinetic(lambda: atv.md.thermostat.CSVR(1.0, 0.02, 0.002, 7)), FREE - 1.5, FREE - 1.5, (_MD,)),
    # Eight constraints and the momentum of the group take 11 of its 48 degrees of freedom.
    Sampler("csvr-group-constraints", _rigid_group, 37 / 2, 37 / 2, (_MD,)),
    Sampler("nose-hoover", _dense_argon, (3 * 27 - 3) / 2, (3 * 27 - 3) / 2, (_MD,)),
    # The baths include all three translations per body, even with total momentum zero.
    Sampler("rigid-nvt-translation", lambda: catalog.rigid_nvt_samples(False), 3 * 72 / 2, None, (_MD,), 100),
    Sampler("rigid-nvt-rotation", lambda: catalog.rigid_nvt_samples(True), (2 + 3) * 36 / 2, None, (_MD,), 100),
    Sampler("configurational", _configurational, 1.0, None, (_MD,), 100),
    Sampler("brownian", _diffusion, 1.5, 1.5, (_MD,)),
    Sampler("brownian-drift", _brownian_drift, 0.04 / np.sqrt(0.02), 1.0, (_MD,), 4096),
    Sampler("barostat", _barostat, 32.0, 32.0, (_MD,), 100),
    Sampler("ring-polymer", _ring_polymer, 1.0, 2 / 3 / 16 * (_MODES**2).sum() / _MODES.sum() ** 2, (_MD, _PATH)),
    Sampler("rpmd-pile", _rpmd_pile, 1.0, 2 / 3, (_MD, _PATH), 640),
    Sampler("replica-exchange", _exchange, _BOND[0], _BOND[1] - _BOND[0] ** 2, (_MD, _PATH)),
    Sampler("replica-exchange-composite", _composite_exchange, 1.5, 1.5, (_MD, _PATH)),
    Sampler("rigid-dimer", _rigid_dimer, 1.0, 1 / 6, (_MC,)),
    Sampler("metropolis", _spring, 1.5, 1.5, (_MC,)),
    Sampler("gibbs", _gibbs, 2.0, 4 / 3, (_MC,)),
    Sampler("gibbs-volume", _gibbs_volume, 5 / 14, 3 / 196, (_MC,)),
    Sampler("grand-canonical", _open_gas, 20.0, 20.0, (_MC,)),
    Sampler("mixture-gcmc", _mixture_gas, 4.0, 4.0, (_MC,)),
    Sampler("identity-exchange", _identity_exchange, _IDENTITY_P, _IDENTITY_P * (1 - _IDENTITY_P), (_MC,)),
    Sampler("interphase-rotation", _interphase_rotation, 0.5, 0.25, (_MC,), 32),
    # Sum exp(-U)/D over axial signs per path. The products of these sums
    # are 0.000762271184560268 (straight) and 0.000511302313488706 (crossed).
    Sampler("interphase-interchain", _interphase, 0.4014705977095044, 0.2402919568842777, (_MC,)),
    Sampler("semigrand-transmutation", _semigrand, 0.75, 0.75 * 0.25 / 16, (_MC,)),
    Sampler("isobaric", _soft_box, 11 / 0.1, 11 / 0.1**2, (_MC,)),
]


@cases("row", ROWS)
def test_sampler_draws_its_ensemble(row, check):
    source = row.samples()
    blocks = np.array([[next(source) for _ in range(row.length)] for _ in range(BLOCKS)], dtype=float)
    for what, values, exact in (
        ("mean", blocks.mean(axis=1), row.mean),
        ("variance", ((blocks - row.mean) ** 2).mean(axis=1), row.variance),
    ):
        if exact is None:
            continue
        error = values.std(ddof=1) / np.sqrt(BLOCKS)
        check(f"{what}_statistical_error", error, 0.05 * exact, "1")  # else too few samples to tell
        check(what, abs(values.mean() - exact), 4 * error, "1")


@cases("row", [catalog.ConfigTemperatureEquilibrium()])
def test_configurational_and_kinetic_temperatures_agree(row, check):
    """Each independent replica contributes one block of paired samples."""
    replicas = 16
    blocks = []
    max_momentum = 0.0
    for seed in range(37, 37 + replicas):
        samples = []
        for frame, observer in row.samples(seed):
            atoms = frame["atoms"]
            kinetic = 2 * _kinetic_energy(frame) / (3 * len(atoms["mass"]) - 3)
            samples.append((observer.force_sq, observer.laplacian, observer.temperature, kinetic))
            max_momentum = max(max_momentum, *(abs(np.sum(atoms["v" + c])) for c in "xyz"))
        blocks.append(np.mean(samples, axis=0))
    check("total_momentum", max_momentum, 1e-8, "lj")
    force_sq, trace, instant, kinetic = np.transpose(blocks)
    # Delete a whole replica from both temperatures to preserve their covariance.
    ratio = force_sq.sum() / trace.sum()
    deleted = (force_sq.sum() - force_sq) / (trace.sum() - trace) - (kinetic.sum() - kinetic) / (replicas - 1)
    jackknife = np.sqrt((replicas - 1) * np.var(deleted))
    paired = instant - kinetic
    for name, delta, error in (
        ("ratio", ratio - kinetic.mean(), jackknife),
        ("instantaneous", paired.mean(), paired.std(ddof=1) / np.sqrt(replicas)),
        ("kinetic", kinetic.mean() - 1, kinetic.std(ddof=1) / np.sqrt(replicas)),
    ):
        assert error > 0
        check(f"{name}_statistical_error", error, 0.01, "lj")
        check(name, abs(delta), 5 * error, "lj")
