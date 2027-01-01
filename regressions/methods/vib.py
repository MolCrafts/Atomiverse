"""Vibrations: systems, calls and rows."""

from __future__ import annotations

import atomiverse as atv
import numpy as np
from model import SIZE, Method, energy_only
from systems import (
    argon,
)


def _phonon_free_energy(frame):
    """Fold a four-site vector spring ring into a one- or two-site cell."""
    n = len(frame["atoms"]["x"])
    row = [4.0, -2.0, 0.0, -2.0]
    ifcs = np.kron([np.roll(row, i) for i in range(4)], np.eye(3))
    modes = atv.vibration.Phonon(na=4 // n, acoustic_sum_rule=True).run_from_cartesian(frame, ifcs)
    qx, weights = ((0, 0.25, 0.5), (1, 2, 1)) if n == 1 else ((0, 0.5), (1, 1))
    mesh = atv.vibration.PhononDispersion()
    mesh.set_qfrac([[x, 0, 0] for x in qx])
    bands = mesh.compute(modes, frame)
    free, _ = atv.vibration.phonon_thermodynamics(
        bands.frequencies_cm, bands.qfrac, weights, [300], gamma_tolerance_cm=1e-3
    )
    return float(free[0])


# fmt: off
METHODS = [
    Method("phonon-harmonic-thermodynamics", lambda: argon(1), energy_only(_phonon_free_energy), frozenset({SIZE}), ("ATV_BUILD_VIB",)),
]
# fmt: on
