"""Buffered 14-7 on bonded sites through the two local drivers."""

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp

Buffered147 = atv.potentials.pair.Buffered147
needs_neighbor = pytest.mark.skipif(not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")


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


def system():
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
    types = [1, 2, 2, 1, 2, 2]
    bonds = [[0, 1], [0, 2], [3, 4], [3, 5]]
    f = molpy.Frame()
    f.box = molpy.Box.from_lengths_tilts([30.0, 32.0, 34.0], [0.0, 0.0, 0.0])
    f.meta["units_style"] = "real"
    rows = np.arange(len(types))[::-1].copy()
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


def check_result(frame):
    # Water with 0.91 reduction, pinned by the PairBuffered147 launch test.
    assert frame.meta["energy"] == pytest.approx(-0.08425530568401128, rel=1e-8)
    assert frame.meta["energy_pair"] == frame.meta["energy"]
    assert np.shape(frame.meta["stress"]) == (6,)
    atoms = frame["atoms"]
    assert all(np.shape(atoms[key]) == (6,) for key in ("fx", "fy", "fz"))
    assert atoms["fx"][np.argmin(atoms["tag"])] == pytest.approx(-0.00047686668663160514, rel=1e-8)


@needs_neighbor
def test_evaluate():
    pair = Buffered147({1: (3.405, 0.110), 2: (2.655, 0.0135, 0.91)}, 9.0, bond_bound=1.2)
    driver = atv.Evaluate(units="real")
    driver.set_neighbor(atv.neighbor.NeighborList(pair.neighbor_cutoff, 2.0))
    driver.set_evaluator(pair)
    frame = system()
    driver.run(frame)
    check_result(frame)


@needs("ATV_BUILD_MD")
def test_md_initial_forces():
    frame = system()
    driver = atv.md.MD(dt=1.0, units="real")
    pair = Buffered147({1: (3.405, 0.110), 2: (2.655, 0.0135, 0.91)}, 9.0, bond_bound=1.2)
    driver.set_neighbor(atv.neighbor.NeighborList(pair.neighbor_cutoff, 2.0))
    driver.set_evaluator(pair)
    del pair
    driver.run(frame, 0)
    check_result(frame)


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
        driver.run(system())
