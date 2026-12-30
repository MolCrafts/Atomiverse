"""Buffered 14-7 on bonded sites through the two local drivers."""

from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp

Buffered147 = atv.potentials.pair.Buffered147
needs_neighbor = pytest.mark.skipif(not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")

# LAMMPS 22 Jul 2025 (2025.7.22.4.0), atom_style amoeba, real, newton on,
# pair_style amoeba include hal, zero bonds, no-axis zero multipoles,
# special_bonds lj/coul 0.5 0.5 0.5 one/five yes, run 0. R-MIN DIAMETER,
# CUBIC-MEAN/HHG, taper 8.1 to 9.0, neighbor 2 bin. Rows follow CASES.
# Columns: pe (= evdwl), compute pair amoeba [1], six pressure NULL pair
# components times volume / nktv2p, gather_atoms f by ID (zero-padded).
PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/buffered_147.npy")
CASES = [
    ("water", 0.0, (0, 0, 1, 1)),
    ("water", 0.73, (0, 0, 1, 1)),
    ("water", 0.91, (0, 0, 1, 1)),
    ("water", 1.0, (0, 0, 1, 1)),
    ("override", 0.91, (0, 0, 1, 1)),
    ("switch", 0.91, (0, 0, 1, 1)),
    ("chain", 0.82, (0, 0, 0, 0)),
    ("chain", 0.82, (0, 0, 0.45, 0)),
    ("chain", 0.82, (0, 0, 0, 0.65)),
    ("chain", 0.82, (0, 0.2, 0.45, 0.65)),
    ("chain", 0.82, (0.03, 0, 0, 0)),
]


def test_read_only_parameters():
    coeffs = {2: [3, 1], 7: [4, 2, 0.75]}
    defaults = Buffered147(coeffs, 9, bond_bound=1.2)
    assert defaults.coeffs == coeffs
    assert defaults.overrides == {}
    assert defaults.bond_bound == 1.2
    assert defaults.taper == 8.1
    assert defaults.special == [0, 0, 1, 1]

    overrides = {(7, 2): [3.5, 1.5]}
    weights = [0, 0.2, 0.45, 0.65]
    pair = Buffered147(coeffs, 9, bond_bound=2, taper=7.5, special=weights, overrides=overrides)
    for name in ("coeffs", "overrides", "bond_bound", "taper", "special", "cutoff", "neighbor_cutoff"):
        with pytest.raises(AttributeError):
            setattr(pair, name, getattr(pair, name))
    pair.coeffs[7][2] = 0
    pair.overrides[7, 2][0] = 0
    pair.special[0] = 1
    assert pair.coeffs == coeffs
    assert pair.overrides == overrides
    assert pair.special == weights
    assert pair.bond_bound == 2
    assert pair.taper == 7.5
    assert pair.cutoff == 9
    assert pair.neighbor_cutoff == 10


def system(case, reverse=False):
    if case == "chain":
        xyz = np.array(
            [[29.51, 4.46, 5.47], [0.30, 4.1, 5.2], [1.56, 4.74, 5.64], [2.88, 4.46, 6.26], [3.62, 4.89, 6.61]]
        )
        types = [2, 1, 1, 1, 2]
        bonds = [[0, 1], [1, 2], [2, 3], [3, 4]]
    else:
        xyz = np.array(
            [
                [0.30, 4.1, 5.2],
                [29.49, 4.46, 5.47],
                [0.51, 3.25, 5.58],
                [27.22, 5.28, 6.16],
                [27.35, 6.18, 5.86],
                [26.49, 5.07, 6.73],
            ]
        )
        if case == "switch":
            xyz[3:, 0] -= 5.3
        types = [1, 2, 2, 1, 2, 2]
        bonds = [[0, 1], [0, 2], [3, 4], [3, 5]]
    f = molpy.Frame()
    f.box = molpy.Box.from_lengths_tilts([30.0, 32.0, 34.0], [0.0, 0.0, 0.0])
    f.meta["units_style"] = "real"
    rows = np.arange(len(types))
    if reverse:
        rows = rows[::-1].copy()
    a = molpy.Block()
    a.insert("tag", (rows * 7 + 3).astype(np.int32))
    ids = np.array(types, dtype=np.uint64)[rows]
    a.insert("type_id", ids)
    a.insert("mass", np.where(ids == 1, 15.995, 1.008))
    for key, values in zip("xyz", xyz[rows].T, strict=True):
        a.insert(key, values.copy())
        a.insert("v" + key, np.zeros(len(rows)))
    f["atoms"] = a
    b = molpy.Block()
    for key, values in zip(("atomi", "atomj"), np.argsort(rows)[bonds].T, strict=True):
        b.insert(key, values.astype(np.uint64))
    b.insert("type_id", np.ones(len(bonds), dtype=np.uint64))
    f["bonds"] = b
    return f


def check_pin(frame, index):
    atoms = frame["atoms"]
    forces = np.column_stack([atoms[key] for key in ("fx", "fy", "fz")])[np.argsort(atoms["tag"])]
    actual = np.r_[frame.meta["energy"], frame.meta["energy_pair"], frame.meta["stress"], forces.ravel()]
    np.testing.assert_allclose(actual, PINS[index, : len(actual)], rtol=1e-8, atol=0)


@needs_neighbor
@pytest.mark.parametrize("index", range(len(CASES)))
def test_evaluate(index):
    case, k, scales = CASES[index]
    pair = Buffered147(
        {1: (3.405, 0.110), 2: (2.655, 0.0135, k)},
        9.0,
        bond_bound=1.2,
        special=scales,
        overrides={(2, 1): (3.03, 0.052)} if case == "override" else {},
    )
    driver = atv.Evaluate(units="real")
    driver.set_neighbor(atv.neighbor.NeighborList(pair.neighbor_cutoff, 2.0))
    driver.set_evaluator(pair)
    for reverse in (False, True):
        frame = system(case, reverse)
        driver.run(frame)
        check_pin(frame, index)


@needs("ATV_BUILD_MD")
def test_md_initial_forces():
    frame = system("water", True)
    driver = atv.md.MD(dt=1.0, units="real")
    pair = Buffered147({1: (3.405, 0.110), 2: (2.655, 0.0135, 0.91)}, 9.0, bond_bound=1.2)
    driver.set_neighbor(atv.neighbor.NeighborList(pair.neighbor_cutoff, 2.0))
    driver.set_evaluator(pair)
    del pair
    driver.run(frame, 0)
    check_pin(frame, 2)


@pytest.mark.parametrize("overrides", [{(1, 3): (2, 1)}, {(1, 2): (3, 1), (2, 1): (2, 1)}, {(1, 2): (3, -1)}])
def test_inconsistent_overrides(overrides):
    with pytest.raises(ValueError, match="overrides"):
        Buffered147({1: (3, 1), 2: (4, 1)}, 9.0, bond_bound=1.0, overrides=overrides)


@needs_neighbor
@pytest.mark.parametrize("coeffs,error", [({1: (3, 1)}, "type_id"), ({1: (3, 1), 2: (3, 1, 0.91)}, "bond_bound")])
def test_invalid_frame(coeffs, error):
    pair = Buffered147(coeffs, 9.0, bond_bound=0.5)
    driver = atv.Evaluate(units="real")
    driver.set_neighbor(atv.neighbor.NeighborList(pair.neighbor_cutoff, 2.0))
    driver.set_evaluator(pair)
    with pytest.raises(ValueError, match=error):
        driver.run(system("water"))
