"""Bond-only CHO pins from LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0).

Periodic 28 A cube, real units, zero charges, checkqeq no, 5 A neighborhood,
0.5 A skin, bond_graph_cutoff 0. From ffield.reax.cho (2011-02-18), zero
kc2, atomic and off-diagonal vdW depths, p_ovun5, p_lp2 and p_ovun1,
and omit angles, torsions and H bonds. c_terms[1] and reaxff/atom match
the unmodified field. Forces and pair pressure times V/68568.415 are
from the isolated deck only.
"""

from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp

pytestmark = pytest.mark.skipif(not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")

TEXT = (Path(__file__).resolve().parents[2] / "tests/data/reaxff_cho.txt").read_text()
LABELS = {6: "C", 1: "H", 8: "O"}
ASYM = [
    [1, 27.62, 9.2, 8.1],
    [1, 1.04, 9.43, 8.28],
    [3, 2.23, 9.04, 8.63],
    [2, 27.19, 10.12, 8.42],
    [2, 27.33, 8.55, 7.33],
    [2, 0.96, 10.44, 7.91],
]


def _frame(points):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(28)
    frame.meta["units_style"] = "real"
    atoms = molpy.Block()
    for key, col in zip("xyz", np.array(points, dtype=float)[:, 1:].T, strict=True):
        atoms.insert(key, col.copy())
    atoms.insert("tag", np.arange(1, len(points) + 1, dtype=np.int32))
    atoms.insert("type_id", np.zeros(len(points), dtype=np.uint64))
    atoms.insert("atomic_number", np.array([[0, 6, 1, 8][p[0]] for p in points], dtype=np.uint64))
    frame["atoms"] = atoms
    return frame


def _driver(term):
    return (
        atv.Evaluate(units="real")
        .set_neighbor(atv.neighbor.NeighborList(term.neighbor_cutoff, 0.5))
        .set_evaluator(term)
    )


def _check(frame, term, energy, orders, totals, forces, virial):
    actual = sorted((*tags, bo) for tags, bo in zip(term.bond_tags, term.bond_orders, strict=True))
    np.testing.assert_allclose(actual, orders, rtol=1e-8, atol=0)
    sums = np.zeros(len(totals))
    for i, j, order in actual:
        sums[i - 1] += order
        sums[j - 1] += order
    np.testing.assert_allclose(sums, totals, rtol=1e-8, atol=0)
    for key in ("energy", "energy_bond"):
        np.testing.assert_allclose(frame.meta[key], energy, rtol=1e-8, atol=0)
    atoms = frame["atoms"]
    f = np.column_stack([atoms[k] for k in ("fx", "fy", "fz")])
    np.testing.assert_allclose(f[np.argsort(atoms["tag"])], forces, rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], virial, rtol=1e-8, atol=0)


OVER = [
    [1, 12.1, 12.2, 12.3],
    [1, 13.44, 12.42, 12.18],
    [2, 11.55, 13.04, 12.71],
    [2, 11.59, 11.42, 12.84],
    [2, 11.89, 12.12, 11.24],
    [3, 13.87, 13.54, 12.48],
]
CO = [[1, 27.7, 5.1, 8.2], [3, 0.81, 5.22, 8.31]]
FAR = [[1, 5, 6, 7], [3, 11, 6, 7]]


def _parameters(mode):
    if mode == "bond":
        return TEXT
    # Dissociation only (g10 = 0), optionally retaining just one depth
    # or disabling both order corrections. Keep the atom radii unchanged.
    rows = TEXT.splitlines()
    rows[12] = "0"
    for i in range(59, 71, 2):
        first, second = rows[i].split(), rows[i + 1].split()
        if mode == "raw":
            first[7] = second[6] = "0"
        elif mode != "dissociation":
            for j, key in enumerate(("sigma", "pi", "pipi"), 2):
                if mode != key:
                    first[j] = "0"
        rows[i] = " ".join(first)
        rows[i + 1] = " ".join(second)
    return "\n".join(rows)


def _references():
    # Each length-prefixed record holds c_terms[1], xyz forces by tag,
    # the six virials, coordination by tag and the local (i,j,B) table.
    values = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/reaxff_bonds.npy")
    for name, points in (("asym", ASYM), ("over", OVER), ("co", CO)):
        modes = ["bond", "dissociation"]
        if name == "asym":
            modes.extend(("sigma", "pi", "pipi", "raw"))
        for mode in modes:
            size = int(values[0])
            row, values = values[1 : size + 1], values[size + 1 :]
            yield pytest.param(points, mode, row, id=f"{name}-{mode}")
    assert not values.size


@pytest.mark.parametrize("points, mode, row", list(_references()))
def test_run_periodic_cho(points, mode, row):
    term = atv.potentials.ReaxFFBonds(_parameters(mode), LABELS)
    frame = _frame(points)
    _driver(term).run(frame)
    n = len(points)
    forces = row[1 : 1 + 3 * n].reshape(n, 3)
    virial = row[1 + 3 * n : 7 + 3 * n]
    totals = row[7 + 3 * n : 7 + 4 * n]
    orders = row[8 + 4 * n :].reshape(int(row[7 + 4 * n]), 3)
    _check(frame, term, row[0], orders, totals, forces, virial)


@pytest.mark.parametrize("points", [ASYM, OVER, CO, FAR])
def test_zero_depths_leave_no_energy_or_gradient(points):
    term = atv.potentials.ReaxFFBonds(_parameters("zero"), LABELS)
    frame = _frame(points)
    _driver(term).run(frame)
    assert frame.meta["energy"] == frame.meta["energy_bond"] == 0
    np.testing.assert_array_equal(frame.meta["stress"], np.zeros(6))
    for key in ("fx", "fy", "fz"):
        np.testing.assert_array_equal(frame["atoms"][key], np.zeros(len(points)))


def test_run_reorders_tags_and_clears_dissociated_edges():
    term = atv.potentials.ReaxFFBonds(TEXT, LABELS)
    assert term.neighbor_cutoff == 5
    assert term.device == "cpu"
    driver = _driver(term)
    frame = _frame(CO[::-1])
    frame["atoms"].insert("tag", np.array([31, 7], dtype=np.int32))
    driver.run(frame)
    tags = term.bond_tags
    orders = term.bond_orders
    np.testing.assert_array_equal(tags, [[7, 31]])
    np.testing.assert_allclose(orders, [2.4205502823281124], rtol=1e-8, atol=0)
    tags[:] = 0
    orders[:] = 0
    np.testing.assert_array_equal(term.bond_tags, [[7, 31]])
    assert term.bond_orders[0] > 2
    for distance in (2.1, 3.8, 4.99, 5.01, 6.0):
        frame = _frame([[1, 5.0, 6.0, 7.0], [3, 5.0 + distance, 6.0, 7.0]])
        driver.run(frame)
        if distance < 3:
            assert term.bond_orders.size == 1
        else:
            assert term.bond_tags.shape == (0, 2)
            assert term.bond_orders.shape == (0,)
            assert frame.meta["energy"] == 0


def test_run_checks_edge_limit_after_rebuild():
    term = atv.potentials.ReaxFFBonds(TEXT, LABELS)
    # All carbon pairs are within 0.65 Å. A half list has (n - 1) / 2 edges per atom.
    dense = [[1, 10 + 0.01 * i, 10, 10] for i in range(66)]
    larger = [[1, 10 + 0.1 * i, 10, 10] for i in range(80)]
    for previous in (dense[:65], larger):
        _driver(term).run(_frame(previous))
        with pytest.raises(ValueError, match="more than 32 retained bonds"):
            _driver(term).run(_frame(dense))


def test_run_requires_covering_neighbor_list():
    term = atv.potentials.ReaxFFBonds(TEXT, LABELS)
    for driver in [
        atv.Evaluate(units="real"),
        atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(4.0, 0.5)),
    ]:
        with pytest.raises((ValueError, RuntimeError), match=r"(?i)neighbor|cutoff"):
            driver.set_evaluator(term).run(_frame(CO))


def test_run_requires_species_mapping():
    with pytest.raises((ValueError, RuntimeError), match="atomic_number"):
        _driver(atv.potentials.ReaxFFBonds(TEXT, {6: "C"})).run(_frame(CO))


@needs("ATV_BUILD_MD")
def test_md_retains_borrowed_term():
    frame = _frame(CO)
    for key in ("vx", "vy", "vz"):
        frame["atoms"].insert(key, np.zeros(2))
    frame["atoms"].insert("mass", np.array([12.0, 15.999]))
    driver = atv.md.MD(device="cpu", units="real")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(0.1))
    driver.set_neighbor(atv.neighbor.NeighborList(5.0, 0.5))
    driver.set_evaluator(atv.potentials.ReaxFFBonds(TEXT, LABELS))
    driver.run(frame, 0)
    np.testing.assert_allclose(frame.meta["energy"], -377.4037337719313, rtol=1e-8, atol=0)
