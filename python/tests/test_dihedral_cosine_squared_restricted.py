"""Restricted torsion pins through the public Frame interface."""

import gc
from math import radians
from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, periodic 12 x 13 x 14,
# pair_style zero 4, dihedral_style cosine/squared/restricted. Consecutive
# quadruplets with (type, K, degrees) = (1, 2, 120), (2, 0.7, 37).
# run 0, thermo_modify norm no. pe = edihed, gather_atoms f in tag order,
# volume * compute pressure NULL dihedral (xx yy zz xy xz yz).
_PINS = [
    pytest.param(
        [[11.125, 4.5, 3.25], [11.75, 5, 4], [0.25, 6, 4.25], [0.875, 5.75, 5.375], [1.5, 6.875, 5.625]],
        1683.6469708206012,
        [
            87946.05209535337,
            -30781.118233373505,
            -52767.63125721086,
            -120093.06293742481,
            42307.77864683652,
            70955.01128750212,
            -13258.704159059675,
            3696.0687151727634,
            10420.845887812426,
            25773.89295970555,
            -7139.037699813549,
            -15905.282244240127,
            19631.822041425563,
            -8083.691428822232,
            -12702.943673863556,
        ],
        [
            1755.6835130377876,
            -1424.571872042332,
            -331.1116409972019,
            -1091.6441592843257,
            -1933.4014743683656,
            1057.6804447435916,
        ],
        id="mixed",
    ),
    pytest.param(
        [[5.500244140625, 6, 4.25], [5, 5, 4], [5.5, 6, 4.25], [6.125, 5.75, 5.375]],
        0.6832356819836485,
        [
            -800.4285439351979,
            846.6336520750203,
            -1785.6775204298804,
            -0.07094509511671276,
            0.2519018977320684,
            -0.08404890037968471,
            800.7703703026957,
            -846.9782238817254,
            1785.5904864213876,
            -0.27088127238112336,
            0.09266990897296745,
            0.17108290887234,
        ],
        [
            -0.32924537266407317,
            -0.27506937497533646,
            0.21348049757627632,
            0.1386654132056709,
            -0.28700515765116086,
            0.04127817316149024,
        ],
        id="floor",
    ),
    # Trans, then cis, each approached from the two sides of the plane.
    *[
        pytest.param(
            [[0.5, 5.25, 3.5], [11.75, 5, 4], [0.25, 6, 4.25], last],
            row[0],
            row[1:13],
            row[13:],
            id=label,
        )
        for (label, last), row in zip(
            [
                ("trans-minus", [11.6162109375, 6.0068359375, 4.802734375]),
                ("trans-plus", [11.6337890625, 5.9931640625, 4.822265625]),
                ("cis-minus", [1.1162109375, 6.5068359375, 3.802734375]),
                ("cis-plus", [1.1337890625, 6.4931640625, 3.822265625]),
            ],
            np.load(
                Path(__file__).resolve().parents[2] / "tests/data/reference/dihedral_cosine_squared_restricted.npy"
            ),
            strict=True,
        )
    ],
]


def _frame(xyz, reverse=False):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.ortho([12, 13, 14])
    atoms = molpy.Block()
    n = len(xyz)
    for axis, values in zip("xyz", np.array(xyz, dtype=float).T, strict=True):
        atoms.insert(axis, values.copy())
    atoms.insert("mass", np.ones(n))
    atoms.insert("tag", np.arange(7, 7 + 3 * n, 3, dtype=np.int32))
    frame["atoms"] = atoms
    torsions = molpy.Block()
    for i, axis in enumerate("lkji" if reverse else "ijkl"):
        torsions.insert("atom" + axis, np.arange(i, i + n - 3, dtype=np.uint32))
    torsions.insert("type_id", np.arange(n - 3, dtype=np.uint32))
    frame["dihedrals"] = torsions
    return frame


@pytest.mark.parametrize("xyz, energy, forces, stress", _PINS)
@pytest.mark.parametrize("driver_type", [atv.Evaluate, atv.md.MD])
def test_run_torsions(xyz, energy, forces, stress, driver_type):
    frame = _frame(xyz)
    driver = driver_type(device="cpu", units="lj")
    driver.set_evaluator(atv.potentials.dihedral.CosineSquaredRestricted(K=[2, 0.7], phi0=[radians(120), radians(37)]))
    gc.collect()
    if driver_type is atv.md.MD:
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        driver.run(frame, 0)
    else:
        driver.run(frame)
    got = np.column_stack([np.asarray(frame["atoms"][k]) for k in ("fx", "fy", "fz")])
    np.testing.assert_allclose(
        [frame.meta["energy"], frame.meta["energy_dihedral"]], [energy, energy], rtol=1e-8, atol=0
    )
    np.testing.assert_allclose(got[np.argsort(frame["atoms"]["tag"])].ravel(), forces, rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], stress, rtol=1e-8, atol=0)


def test_coefficients_are_read_only():
    term = atv.potentials.dihedral.CosineSquaredRestricted([2], [0.7])
    for key, value in (("K", 2), ("phi0", 0.7)):
        getattr(term, key)[0] = 99
        assert getattr(term, key) == [value]
        with pytest.raises(AttributeError):
            setattr(term, key, [99])


@pytest.mark.parametrize("sign", [-1, 1])
def test_run_reflected_reversed_tuple_and_background(sign):
    # LAMMPS deck above, derivative case. Reverse the tuple, reflect in z
    # and tilt the cell while keeping the same x image. A separate bond
    # across x adds U=2(1-0.5)^2, Fx(j)=+2 and Wxx=-2.
    xyz = [[11.5, 6, 4], [11.5, 5, 4], [0.5, 5, 4], [0.5, 5.6, 4 + sign * 0.8]]
    frame = _frame(xyz, reverse=True)
    frame.box = molpy.Box.from_lengths_tilts([12, 13, 14], [1, -1, 0.5])
    bonds = molpy.Block()
    for key, index in (("atomi", 1), ("atomj", 2), ("type_id", 0)):
        bonds.insert(key, np.array([index], dtype=np.uint32))
    frame["bonds"] = bonds
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_evaluator(atv.potentials.bond.Harmonic([2], [0.5]))
    driver.set_evaluator(atv.potentials.dihedral.CosineSquaredRestricted([2], [radians(120)]))
    driver.run(frame)
    np.testing.assert_allclose(
        [frame.meta[k] for k in ("energy", "energy_dihedral", "energy_bond")],
        [4.28125, 3.78125, 0.5],
        rtol=1e-8,
        atol=0,
    )
    forces = np.column_stack([np.asarray(frame["atoms"][k]) for k in ("fx", "fy", "fz")])
    expected = np.array([[0, 0, -11.171875], [2, 0, 11.171875], [-2, 8.9375, -6.703125], [0, -8.9375, 6.703125]])
    expected[:, 2] *= sign
    # The end forces are normal to their planes, so the four structural zeros are exact.
    np.testing.assert_allclose(forces, expected, rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], [-2, -5.3625, 5.3625, 0, 0, -7.15 * sign], rtol=1e-8, atol=0)
