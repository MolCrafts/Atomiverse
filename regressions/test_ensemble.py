"""A sampler draws the distribution of its ensemble, which is known exactly.

Every row compares the mean and the variance of one observable. All in reduced
units with k_B = 1 and T = 1 unless the row says otherwise.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import atomiverse as av
import numpy as np
import pytest
from catalog import needs
from systems import System

BLOCKS = 40


def _gas(n, length):
    rng = np.random.default_rng(17)
    return System(np.full(n, 18), rng.uniform(0, length, (n, 3)), np.eye(3) * length, "lj", types=np.ones(n)).frame()


def _kinetic(thermostat):
    """Kinetic energy under a thermostat."""

    def samples():
        frame = _gas(16, 8.0)
        driver = av.MD(units="lj")
        driver.set_integrator(av.VelocityVerlet(0.002))
        driver.set_neighbor(av.NeighborList(2.5, 0.3))
        driver.set_evaluator(av.PairLJCut(0.0, 1.0, 2.5))
        driver.set_observer(av.InitVelocity(1.0, 5))
        driver.set_thermostat(thermostat())
        driver.enable_profiling("off")
        driver.run(frame, 500)
        while True:
            driver.run(frame, 25)
            atoms = frame["atoms"]
            v = np.column_stack([atoms["v" + k] for k in "xyz"])
            yield 0.5 * np.sum(np.asarray(atoms["mass"])[:, None] * v**2)

    return samples


def _spring():
    """Potential energy of two atoms on a spring, U = r^2."""
    frame = System(np.array([18, 18]), np.array([[9.0, 9, 9], [9.5, 9, 9]]), np.eye(3) * 20, "lj", topology={"bonds": np.array([[0, 1]])}).frame()
    chain = av.MC(1.0, 23, units="lj")
    chain.set_mover(av.TranslateMove(1.0))
    chain.set_evaluator(av.BondHarmonic([0.0, 1.0], [0.0, 0.0]))
    while True:
        chain.run(frame, 20)
        yield frame.meta["energy"]


def _open_gas():
    """Number of atoms of an ideal gas at a given chemical potential."""
    frame, volume = _gas(20, 5.0), 125.0
    wavelength = 1 / np.sqrt(2 * np.pi * 39.948)  # h = 1 in reduced units
    chain = av.GCMC(1.0, np.log(20 / volume * wavelength**3), 39.948, 29, units="lj")
    chain.set_mover(av.InsertDeleteMove(1, 18, 39.948))
    chain.set_evaluator(av.PairLJCut(0.0, 1.0, 2.0))
    chain.set_neighbor(av.NeighborList(2.0, 0.2))
    while True:
        chain.run(frame, 40)
        yield len(frame["atoms"]["x"])


def _soft_box():
    """Volume of an ideal gas at P = 0.1."""
    frame = _gas(10, 5.0)
    chain = av.NptMC(1.0, 0.1, 31, units="lj")
    chain.set_mover(av.VolumeMove(60.0))
    chain.set_evaluator(av.PairLJCut(0.0, 1.0, 1.0))
    chain.set_neighbor(av.NeighborList(1.0, 0.1))
    while True:
        chain.run(frame, 10)
        yield chain.current_volume()


@dataclass(frozen=True)
class Sampler:
    name: str
    samples: Callable[[], Iterator[float]]
    mean: float
    variance: float
    needs: str = "ATV_BUILD_MC"


FREE = 3 * 16 / 2  # half the degrees of freedom
ROWS = [
    Sampler("langevin", _kinetic(lambda: av.Langevin(1.0, 1.0, 0.02, 0.002, 7)), FREE, FREE, "ATV_BUILD_MD"),
    # CSVR keeps the net momentum at zero: three degrees of freedom less.
    Sampler("csvr", _kinetic(lambda: av.CSVR(1.0, 0.02, 0.002, 7)), FREE - 1.5, FREE - 1.5, "ATV_BUILD_MD"),
    Sampler("metropolis", _spring, 1.5, 1.5),
    Sampler("grand-canonical", _open_gas, 20.0, 20.0),
    Sampler("isobaric", _soft_box, 11 / 0.1, 11 / 0.1**2),
]


@pytest.mark.parametrize("row", [pytest.param(r, id=r.name, marks=needs(r.needs)) for r in ROWS])
def test_sampler_draws_its_ensemble(row):
    source = row.samples()
    blocks = np.array([[next(source) for _ in range(250)] for _ in range(BLOCKS)], dtype=float)
    for what, values, exact in (
        ("mean", blocks.mean(axis=1), row.mean),
        ("variance", ((blocks - row.mean) ** 2).mean(axis=1), row.variance),
    ):
        error = values.std(ddof=1) / np.sqrt(BLOCKS)
        print(row.name, what, values.mean(), "+-", error, "exact", exact)
        assert error < 0.05 * exact, "too few samples to tell"
        assert abs(values.mean() - exact) < 4 * error, what
