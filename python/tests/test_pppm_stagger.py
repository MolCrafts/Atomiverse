"""Independent global observables for the two interlaced ik grids.

LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), metal, periodic, coul/long 10,
pair_modify table 0, pppm/stagger 1e-5, diff ik, gewald 0.32, dielectric
14.399645/14.399645478487878. Rows of pppm_stagger.npy follow the loops
below, then the charged cell and orders 3, 4, 7 in the expanded box.
Each row contains run 0 pe, tag-ordered f, then pxx pyy pzz pxy pxz pyz
times volume / 1.6021765e6. Lengths in Å, energies and virials in eV.
"""

from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_KSPACE", "ATV_BUILD_MD")

_MESH = (16, 18, 20)
_BOX = (32, 36, 40)
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/pppm_stagger.npy")


def _driver(order, mesh=_MESH, *, staggered=True, charge_threshold=None):
    driver = atv.Evaluate(device="cpu", units="metal")
    driver.set_neighbor(atv.neighbor.NeighborList(10.0, 1.0))
    driver.set_evaluator(atv.longrange.CoulLong(0.32, 10.0))
    driver.set_evaluator(
        atv.longrange.KSpacePPPM(0.32, order=order, mesh=mesh, staggered=staggered, charge_threshold=charge_threshold)
    )
    return driver


def _evaluate(driver, positions, charges, lengths=_BOX):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.from_lengths_tilts(lengths, [0.0] * 3)
    atoms = molpy.Block()
    n = len(charges)
    for name, values in zip("xyz", np.asarray(positions, dtype=float).T, strict=True):
        atoms.insert(name, values.copy())
    atoms.insert("charge", np.array(charges, dtype=float))
    atoms.insert("mass", np.ones(n))
    atoms.insert("tag", np.arange(1, n + 1, dtype=np.int32))
    atoms.insert("type_id", np.zeros(n, dtype=np.uint64))
    frame["atoms"] = atoms
    driver.run(frame)
    atoms = frame["atoms"]
    forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])
    return np.r_[frame.meta["energy"], forces[np.argsort(atoms["tag"])].ravel(), frame.meta["stress"]]


@pytest.mark.parametrize("order", [5, 6])
def test_run_across_stencil_boundaries(order):
    driver = _driver(order)
    row = (order - 5) * 15
    for x in (6.99999, 7.0, 7.00001, 7.99999, 8.00001):
        positions = np.array([(x, 2, 4.3), (18.9, 5.5, 7.7), (1.1, 22.3, 19.4), (28.8, 32.1, 25.6)])
        for shift in ((0, 0, 0), (1, 1, 1), (4.37, -2.21, 0.53)):
            actual = _evaluate(driver, (positions + shift) % _BOX, [1, -1, 0.75, -0.75])
            np.testing.assert_allclose(actual, _PINS[row], rtol=1e-8, atol=0)
            row += 1


@pytest.mark.parametrize("row,order", [(30, 5), (31, 3), (32, 4), (33, 7)])
def test_run_charged_and_expanded_cells(row, order):
    positions = [(8.00001, 2, 4.3), (18.9, 5.5, 7.7), (1.1, 22.3, 19.4), (28.8, 32.1, 25.6)]
    charges = [1, -1, 0.75, -0.5 if row == 30 else -0.75]
    actual = _evaluate(_driver(order), positions, charges, _BOX if row == 30 else (33, 37, 41))
    np.testing.assert_allclose(actual, _PINS[row], rtol=1e-8, atol=0)


def test_staggered_is_explicit_and_read_only():
    cls = atv.longrange.KSpacePPPM
    assert not cls(0.32).staggered
    mesh = cls(0.32, 2.0, 5, staggered=True)
    assert mesh.staggered
    with pytest.raises(AttributeError):
        mesh.staggered = False
    for p in (2, 8):
        with pytest.raises(ValueError, match="order"):
            cls(0.32, order=p, staggered=True)


def test_run_staggered_charge_subset():
    # Insert a site exactly at the threshold into pin 0. It is outside every
    # real cutoff and both grids, so only the Ewald self and background
    # energies change. The staggered virial omits the background.
    q = 0.125
    positions = [(6.99999, 2, 4.3), (16, 18, 20), (18.9, 5.5, 7.7), (1.1, 22.3, 19.4), (28.8, 32.1, 25.6)]
    actual = _evaluate(_driver(5, charge_threshold=-q), positions, [1, q, -1, 0.75, -0.75])
    expected = np.insert(_PINS[0], 4, [0.0] * 3)
    expected[0] -= 14.399645478487878 * q**2 * (0.32 / np.sqrt(np.pi) + np.pi / (2 * 0.32**2 * np.prod(_BOX)))
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0)


def test_run_odd_mesh_symmetry():
    # Same run 0 settings as above, now a 15³ mesh in a 30 Å cube.
    actual = _evaluate(_driver(5, (15,) * 3), [(4, 6, 8), (16, 6, 8)], [1, -1], (30,) * 3)
    expected = np.array(
        [
            -1.4010100179646705,
            0.05879889959508987,
            0,
            0,
            -0.05879889959508977,
            0,
            0,
            -1.495628494510889,
            0.0469261404963361,
            0.04692614049633686,
            0,
            0,
            0,
        ]
    )
    nonzero = expected != 0
    np.testing.assert_allclose(actual[nonzero], expected[nonzero], rtol=1e-8, atol=0)
    np.testing.assert_allclose(actual[~nonzero], 0, rtol=0, atol=1e-12)


def test_run_includes_one_screened_pair():
    # Same mesh, alpha and units, with a 2 Å oracle cutoff to isolate elong
    # and the reciprocal f and pressure. Add C q1 q2 erfc(alpha r)/r and its
    # exact force and virial at r = sqrt(29) Å for the 10 Å total. This
    # avoids the reference pair's polynomial approximation to erfc.
    actual = _evaluate(_driver(5), [(4, 6, 8), (8, 9, 10)], [1, -1])
    expected = [
        -2.696892312187302,
        0.36071243622407667,
        0.2732719888245618,
        0.18332063915822996,
        -0.3607124362240766,
        -0.27327198882456166,
        -0.18332063915823,
        -1.4860497849678558,
        -0.8358507070839006,
        -0.37078680003911196,
        -1.077688888353339,
        -0.7198879136801809,
        -0.5444009524924496,
    ]
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0)


def test_run_ordinary_grid_does_not_match_staggered_pin():
    positions = [(6.99999, 2, 4.3), (18.9, 5.5, 7.7), (1.1, 22.3, 19.4), (28.8, 32.1, 25.6)]
    actual = _evaluate(_driver(5, staggered=False), positions, [1, -1, 0.75, -0.75])
    assert not np.isclose(actual[0], _PINS[0, 0], rtol=1e-8, atol=0)
