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
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv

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
    for key, col in zip("xyz", np.array(points)[:, 1:].T, strict=True):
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


def test_run_asymmetric_periodic_bonds():
    term = atv.potentials.ReaxFFBonds(TEXT, LABELS)
    frame = _frame(ASYM)
    _driver(term).run(frame)
    _check(
        frame,
        term,
        -806.3397831367635,
        [
            [1, 2, 1.2852434980841478],
            [1, 4, 0.9652559655388663],
            [1, 5, 0.968652811534558],
            [1, 6, 0.008321149654155579],
            [2, 3, 1.5201719648394996],
            [2, 4, 0.00039483692804164014],
            [2, 5, 0.00008722124827498156],
            [2, 6, 0.962108815145576],
            [3, 6, 0.004469658747498716],
            [4, 5, 0.0009316591236570336],
            [4, 6, 0.0008713893618238878],
        ],
        [
            3.227473424811728,
            3.7680063362455374,
            1.5246416235869982,
            0.9674538509523888,
            0.9696716919064899,
            0.9757710129090542,
        ],
        [
            [243.52441710316313, 93.1243728880222, -8.301220914395865],
            [40.739105444542645, -53.792918697970045, 24.51127118367984],
            [-365.2430690218047, 120.55033308335888, -107.72337265706912],
            [47.67353717501964, -105.19092745349758, -36.731612051822786],
            [31.170776185719898, 71.25248307126961, 83.85782542166181],
            [2.135233113359522, -125.94334289118306, 44.387109017946116],
        ],
        [
            -922.1128141228704,
            -330.91993703248045,
            -137.43955083985705,
            94.05522403659947,
            -195.39744766007584,
            -10.387322432126544,
        ],
    )
