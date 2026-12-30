"""Sanyal–Shell local-density embedding on a periodic binary mixture."""

from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp

pytestmark = pytest.mark.skipif(not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")

WINDOWS = [
    (1.2, 4.6, [0], [1], 0, 4, [0.03, -0.2, 0.17, 0.09, 0.34]),
    (1.6, 5.0, [1], [0, 1], 0, 6, [0.01, 0.13, -0.22, 0.31, 0.05]),
    (1.0, 4.2, [0, 1], [0], 0.25, 3.25, [-0.04, 0.26, 0.15, -0.16, 0.12]),
    (1.5, 4.8, [0, 1], [0, 1], 0, 2, [0.06, -0.14, 0.11, 0.24, -0.09]),
]
MIXTURE = [
    (0, 0.6, 2.3, 3.1),
    (1, 14.8, 2.9, 3.6),
    (0, 2.8, 3.9, 2.2),
    (1, 1.5, 5.2, 4.9),
    (1, 15.6, 1.3, 5.7),
    (0, 8.2, 11, 10),
]
AXIS = [(0, 4, 4, 4), (1, 7, 4, 4)]

# LAMMPS 22 Jul 2025 update 4 (2025.7.22.4.0), units metal, periodic 16 Å cube,
# create_atoms single in row order, types + 1, mass * 39.948, neighbor 0.3 bin.
# pair_style local/density, pair_coeff * * with WINDOWS (5 knots per window)
# together and individually. run 0 pre yes post no, thermo_modify norm no.
# pe = epair = evdwl, gather_atoms f by ID, compute pressure NULL pair
# times volume / 1.6021765e6 in xx yy zz xy xz yz order.
# Rows are the mixture followed by one row per window in input order.
_MIXED = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/pair_local_density.npy")


def system(sites, typed=True):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(16.0)
    atoms = molpy.Block()
    order = np.arange(len(sites))[::-1]
    rows = np.asarray(sites, dtype=float)[order]
    for name, column in zip("xyz", rows[:, 1:].T, strict=True):
        atoms.insert(name, column.copy())
    atoms.insert("tag", (order + 1).astype(np.int32))
    atoms.insert("mass", np.full(len(rows), 39.948))
    if typed:
        atoms.insert("type_id", rows[:, 0].astype(np.uint64))
    frame["atoms"] = atoms
    return frame


def test_evaluate_windows():
    term = atv.potentials.pair.LocalDensity(WINDOWS)
    driver = atv.Evaluate(device="cpu", units="metal")
    driver.set_neighbor(atv.neighbor.NeighborList(term.cutoff, 0.3))
    frame = system(MIXTURE)
    driver.set_evaluator(term).run(frame)
    atoms = frame["atoms"]
    forces = np.column_stack([atoms["f" + k] for k in "xyz"])[np.argsort(atoms["tag"])]
    actual = [frame.meta["energy"], *forces.ravel(), *frame.meta["stress"]]
    np.testing.assert_allclose(actual, _MIXED[0], rtol=1e-8, atol=0, equal_nan=False)
    assert frame.meta["energy_pair"] == pytest.approx(_MIXED[0, 0], rel=1e-8, abs=0)
    np.testing.assert_allclose(term.channel_energies, _MIXED[1:, 0], rtol=1e-8, atol=0)


@pytest.mark.parametrize("cutoff", [None, 4.9])
def test_evaluate_requires_covering_list(cutoff):
    driver = atv.Evaluate(device="cpu", units="metal")
    if cutoff is not None:
        driver.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.3))
    driver.set_evaluator(atv.potentials.pair.LocalDensity(WINDOWS))
    with pytest.raises(RuntimeError, match=r"(?i)neighbor"):
        driver.run(system(AXIS))


def test_evaluate_requires_type_id():
    driver = atv.Evaluate(device="cpu", units="metal")
    driver.set_neighbor(atv.neighbor.NeighborList(5, 0.3))
    driver.set_evaluator(atv.potentials.pair.LocalDensity(WINDOWS))
    with pytest.raises(ValueError, match="type_id"):
        driver.run(system(AXIS, typed=False))


def test_parameters_are_read_only():
    term = atv.potentials.pair.LocalDensity(windows=WINDOWS)
    assert term.windows == WINDOWS
    assert term.cutoff == 5
    for name in ("windows", "cutoff", "channel_energies"):
        with pytest.raises(AttributeError):
            setattr(term, name, getattr(term, name))
