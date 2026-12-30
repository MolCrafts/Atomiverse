"""Bond and kinetic energies in the cold replica."""

import atomiverse as atv
import numpy as np
from systems import System

from . import _MD, _PATH, Sampler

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


ROWS = [
    Sampler("replica-exchange", _exchange, _BOND[0], _BOND[1] - _BOND[0] ** 2, (_MD, _PATH)),
    Sampler("replica-exchange-composite", _composite_exchange, 1.5, 1.5, (_MD, _PATH)),
]
