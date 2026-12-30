"""Independent global observables for the two interlaced ik grids.

LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), metal, periodic, coul/long 10,
pair_modify table 0, pppm/stagger 1e-5, diff ik, gewald 0.32, dielectric
14.399645/14.399645478487878. Rows of pppm_stagger.npy used here: 0 has
x = 6.99999 at order 5, 27 has x = 8.00001 at order 6, 30 the charged cell,
31 to 33 orders 3, 4, 7 in the expanded box.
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


def _driver(order, *, charge_threshold=None):
    driver = atv.Evaluate(device="cpu", units="metal")
    driver.set_neighbor(atv.neighbor.NeighborList(10.0, 1.0))
    driver.set_evaluator(atv.longrange.CoulLong(0.32, 10.0))
    driver.set_evaluator(
        atv.longrange.KSpacePPPM(0.32, order=order, mesh=_MESH, staggered=True, charge_threshold=charge_threshold)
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


@pytest.mark.parametrize("row,order", [(27, 6), (30, 5), (31, 3), (32, 4), (33, 7)])
def test_run_charged_and_expanded_cells(row, order):
    positions = [(8.00001, 2, 4.3), (18.9, 5.5, 7.7), (1.1, 22.3, 19.4), (28.8, 32.1, 25.6)]
    charges = [1, -1, 0.75, -0.5 if row == 30 else -0.75]
    actual = _evaluate(_driver(order), positions, charges, _BOX if row <= 30 else (33, 37, 41))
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
