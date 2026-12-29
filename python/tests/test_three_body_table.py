"""Tabulated triplets through the public local drivers."""

from itertools import product

import molpy
import numpy as np
import pytest
from _domains import built, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp

if not hasattr(_cpp._Evaluate, "set_neighbor"):
    pytest.skip("needs ATV_BUILD_NEIGHBOR", allow_module_level=True)

DRIVERS = [atv.Evaluate] + ([atv.md.MD] if built("ATV_BUILD_MD") else [])


def _tables():
    tables = {}
    for m, (i, j, k) in enumerate(product("AB", repeat=3), 1):
        rows = []
        for n in range(1, (80 if j == k else 128) + 1):
            u = (1000 * m + n) / 10000
            v = (40 * m + 2 * n) / 1000
            w = (3 * m - n) / 500
            q = 0.017 if i + j + k == "BBA" else 0
            e = 0 if q else (100 * m + n) / 700
            rows.append((u + q, v - q, -u + 2 * q, w, -v + 3 * q, -w + 4 * q, e))
        tables[i, j, k] = (3.5 if j == k else 2.2, 4, 1.0, 3.4, rows)
    return tables


# LAMMPS 22 Jul 2025, wheel 2025.7.22.4.0, metal, threebody/table linear,
# tables above at 1+0.8*p, 1+0.8*q and (h+0.5)*22.5 degrees, full nsq
# skin 0.3, sort off, newton on. Local tag 2 precedes image tag 3.
# run 0: pe = evdwl, gather_atoms f, -sum(stress/atom NULL pair)/1602176.5.
# Pressure times volume / 1602176.5 agrees except for deliberately unbalanced BBA.
_PINS = [
    (
        "AAB",
        [[0.5, 6, 7], [3.33, 6.66, 7.48], [11.19, 7.15, 7.55]],
        0.3628571428571429,
        [
            0.262966,
            0.3602900000000001,
            0.20321000000000006,
            -0.1346,
            -0.17112000000000005,
            -0.09696000000000003,
            -0.12836599999999998,
            -0.18917000000000003,
            -0.10625000000000001,
        ],
        [
            -0.21275853999999994,
            -0.33048470000000013,
            -0.10497830000000005,
            -0.23645689999999994,
            -0.13520930000000003,
            -0.1861811000000001,
        ],
    ),
    (
        "ABA",
        [[0.5, 6, 7], [3.33, 6.66, 7.48], [11.19, 7.15, 7.55]],
        0.5057142857142857,
        [
            0.24516599999999988,
            0.5016900000000002,
            0.27741000000000005,
            -0.27264,
            -0.19458000000000003,
            -0.11574000000000005,
            0.02747400000000011,
            -0.3071100000000001,
            -0.16167,
        ],
        [
            -0.8075621400000002,
            -0.48159930000000023,
            -0.14447370000000004,
            -0.1483472999999998,
            -0.1157565000000001,
            -0.2623089000000001,
        ],
    ),
    (
        "AAB",
        [[0.5, 6, 7], [1.81, 7.15, 7.55], [9.67, 6.66, 7.48]],
        0.3628571428571429,
        [
            -0.26296600000000003,
            0.3602900000000001,
            0.20321000000000006,
            0.12836600000000004,
            -0.18917000000000003,
            -0.10625000000000001,
            0.1346,
            -0.17112000000000005,
            -0.09696000000000003,
        ],
        [
            -0.21275853999999986,
            -0.33048470000000013,
            -0.10497830000000005,
            0.23645690000000005,
            0.13520930000000006,
            -0.1861811000000001,
        ],
    ),
    (
        "ABB",
        [[0.5, 6, 7], [3.33, 6.66, 7.48], [11.19, 7.15, 7.55]],
        0.6371428571428571,
        [
            0.1831339999999998,
            0.6316100000000002,
            0.3434900000000001,
            -0.43163999999999997,
            -0.19964000000000004,
            -0.12572000000000008,
            0.24850600000000017,
            -0.43197000000000013,
            -0.21777,
        ],
        [
            -1.5470840600000004,
            -0.6285279000000004,
            -0.18011910000000006,
            0.000899500000000275,
            -0.07050890000000015,
            -0.33341070000000017,
        ],
    ),
    (
        "BBA",
        [[0.5, 6, 7], [1.81, 7.15, 7.55], [9.67, 6.66, 7.48]],
        0,
        [
            -0.10358599999999996,
            1.0756200000000002,
            0.5754,
            -0.606294,
            -0.7397700000000001,
            -0.3646499999999999,
            0.3989499999999999,
            -0.2880800000000001,
            -0.17114000000000007,
        ],
        [
            -1.9232736399999997,
            -1.0408683000000005,
            -0.2827047,
            -0.1538322999999998,
            0.00663470000000027,
            -0.5322999000000002,
        ],
    ),
    (
        "BAB",
        [[0.5, 6, 7], [3.2, 6.4, 7], [11.05, 7.1, 7]],
        0.9342857142857143,
        [0.061770000000000325, 0.80514, 0, -0.6408, -0.18960000000000005, 0, 0.5790299999999997, -0.61554, 0],
        [-2.5697534999999987, -0.7529339999999998, 0, 0.38061299999999937, 0, 0],
    ),
    ("AAA", [[0.5, 6, 7], [4, 6, 7], [10.8, 6, 7]], 0, [0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]),
]


def _frame(labels, xyz):
    f = molpy.Frame()
    f.meta["units_style"] = "metal"
    f.box = molpy.Box.ortho([12.0, 13.0, 14.0])
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, len(xyz) + 1, dtype=np.int32))
    atoms.insert("mass", np.ones(len(xyz)))
    if labels:
        atoms.insert("type_id", np.array(["AB".index(s) for s in labels], dtype=np.uint64))
    for key, col in zip("xyz", np.asarray(xyz, dtype=float).T, strict=True):
        atoms.insert(key, col.copy())
        atoms.insert("v" + key, np.zeros(len(xyz)))
    f["atoms"] = atoms
    return f


@pytest.mark.parametrize("driver", DRIVERS)
@pytest.mark.parametrize("labels,xyz,energy,forces,stress", _PINS)
def test_run_periodic_triplet(driver, labels, xyz, energy, forces, stress):
    f = _frame(labels, xyz)
    sim = driver(device="cpu", units="metal")
    sim.set_neighbor(atv.neighbor.NeighborList(3.5, 0.3))
    sim.set_evaluator(atv.potentials.pair.ThreeBodyTable({0: "A", 1: "B"}, _tables()))
    if driver is atv.Evaluate:
        args = (f,)
    else:
        sim.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        sim.set_thermo(1, keywords=["pe", "press"])
        args = (f, 0)
    for _ in range(2):
        sim.run(*args)
        order = np.argsort(f["atoms"]["tag"])
        actual = np.column_stack([f["atoms"]["f" + axis][order] for axis in "xyz"])
        np.testing.assert_allclose([f.meta["energy"], f.meta["energy_pair"]], energy, rtol=1e-8, atol=0)
        np.testing.assert_allclose(actual.ravel(), forces, rtol=1e-8, atol=0)
        np.testing.assert_allclose(f.meta["stress"], stress, rtol=1e-8, atol=0)


@pytest.mark.parametrize("cutoff", [None, 3.0])
def test_run_requires_covering_neighbor_list(cutoff):
    sim = atv.Evaluate(units="metal")
    if cutoff is not None:
        sim.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.3))
    sim.set_evaluator(atv.potentials.pair.ThreeBodyTable({0: "A", 1: "B"}, _tables()))
    with pytest.raises((ValueError, RuntimeError), match=r"(?i)neighbor|cutoff"):
        sim.run(_frame(*_PINS[0][:2]))


def test_run_requires_mapped_types():
    sim = atv.Evaluate(units="metal")
    sim.set_neighbor(atv.neighbor.NeighborList(3.5, 0.3))
    sim.set_evaluator(atv.potentials.pair.ThreeBodyTable({2: "A", 3: "B"}, _tables()))
    for labels in ("AAB", None):
        with pytest.raises((ValueError, RuntimeError, IndexError), match="type_id"):
            sim.run(_frame(labels, _PINS[0][1]))


def test_run_rejects_zero_length_active_leg():
    sim = atv.Evaluate(units="metal")
    sim.set_neighbor(atv.neighbor.NeighborList(3.5, 0.3))
    sim.set_evaluator(atv.potentials.pair.ThreeBodyTable({0: "A", 1: "B"}, _tables()))
    with pytest.raises(ValueError, match="positive length"):
        sim.run(_frame("AA", [[4, 5, 6], [4, 5, 6]]))


def test_constructor_accepts_aliases_and_exposes_read_only_properties():
    term = atv.potentials.pair.ThreeBodyTable({0: "A", 1: "A", 2: "B"}, _tables())
    assert term.neighbor_cutoff == 3.5
    assert term.device == "cpu"
    with pytest.raises(AttributeError):
        term.neighbor_cutoff = 4.0


def test_run_selects_order_by_tag_before_sorting_radii():
    # The first two pins have identical positions and opposite neighbour labels.
    # Reverse the tags on the first pin to select the second pin's table.
    labels, xyz = _PINS[0][:2]
    f = _frame(labels, xyz)
    f["atoms"]["tag"] = np.array([1, 3, 2], dtype=np.int32)
    sim = atv.Evaluate(units="metal")
    sim.set_neighbor(atv.neighbor.NeighborList(3.5, 0.3))
    sim.set_evaluator(atv.potentials.pair.ThreeBodyTable({0: "A", 1: "B"}, _tables()))
    sim.run(f)
    _, _, energy, forces, stress = _PINS[1]
    order = np.argsort(f["atoms"]["tag"])
    actual = np.column_stack([f["atoms"]["f" + axis][order] for axis in "xyz"])
    np.testing.assert_allclose(f.meta["energy"], energy, rtol=1e-8, atol=0)
    np.testing.assert_allclose(actual, np.reshape(forces, (3, 3))[[0, 2, 1]], rtol=1e-8, atol=0)
    np.testing.assert_allclose(f.meta["stress"], stress, rtol=1e-8, atol=0)
