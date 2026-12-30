"""Free ring sizes and kinetic energies of ring-polymer modes."""

import atomiverse as atv
import numpy as np
from systems import System

from . import _MD, _PATH, Sampler
from .frames import _gas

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


ROWS = [
    Sampler("ring-polymer", _ring_polymer, 1.0, 2 / 3 / 16 * (_MODES**2).sum() / _MODES.sum() ** 2, (_MD, _PATH)),
    Sampler("rpmd-pile", _rpmd_pile, 1.0, 2 / 3, (_MD, _PATH), 640),
]
