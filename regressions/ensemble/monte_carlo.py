"""Monte Carlo moves and their equilibrium observables."""

import atomiverse as atv
import numpy as np
from systems import System

from . import _MC, Sampler
from .frames import KB, _gas, _pair_on_a_spring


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


ROWS = [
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
