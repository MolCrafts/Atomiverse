"""Public SDK constructors and evaluator slots."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from atomiverse.potentials.pair import SDK


@pytest.mark.parametrize(
    "cross",
    [[1.2, 0.95, 4], ("lj12_5", 1.2, 0.95, 4)],
    ids=["unlabeled-9-6", "lj12_5"],
)
def test_sdk_registration(cross):
    assert atv.potentials.pair.SDK is SDK
    pair = SDK(
        {(0, 0): [1, 1], (1, 0): cross, (1, 1): [0.8, 1]},
        cutoff=3,
        shift=True,
        special=(0, 0.25, 0.75),
    )
    assert pair.cutoff == 4
    atv.md.MD(device="cpu", units="lj").set_evaluator(pair)
    atv.Evaluate(device="cpu", units="lj").set_evaluator(SDK(1, 1, 3))


def test_sdk_requires_explicit_cross_coefficients():
    with pytest.raises(ValueError, match="cross"):
        SDK({(0, 0): [1, 1], (1, 1): [2, 1]}, 3)


def _evaluate(xyz, types, pair, bonds=()):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box(molpy.core.Cell.matrix(np.diag([12.0, 13.0, 14.0]).tolist()))
    atoms = molpy.Block()
    for key, column in zip("xyz", np.array(xyz, dtype=float).T, strict=True):
        atoms.insert(key, column.copy())
    atoms.insert("tag", np.arange(1, len(types) + 1, dtype=np.int32))
    atoms.insert("mass", np.ones(len(types)))
    atoms.insert("type_id", np.array(types, dtype=np.uint64))
    frame["atoms"] = atoms
    if bonds:
        block = molpy.Block()
        for key, column in zip(("atomi", "atomj"), np.array(bonds, dtype=np.uint64).T, strict=True):
            block.insert(key, column.copy())
        block.insert("type_id", np.zeros(len(bonds), dtype=np.uint64))
        frame["bonds"] = block
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_neighbor(atv.neighbor.NeighborList(pair.cutoff, 0.3)).set_evaluator(pair).run(frame)
    return frame


# LAMMPS 22 Jul 2025 (2025.7.22.4.0), units lj, periodic 12 x 13 x 14,
# atom_style bond, bond_style zero, unit masses, zero velocities. Coordinates,
# type IDs and bonds below (add one to IDs). pair_style lj/spica 3.0, tail no,
# neighbor 0.3 bin, thermo_modify norm no, run 0. Columns are special_bonds lj,
# pe = epair (shift no, yes), f by tag, vol * p{xx,yy,zz,xy,xz,yz}.
# fmt: off
_PINS = [
    ((1, 1, 1), (-5.90779515020903, -5.592301857182478),
     [0.719163484903646, 1.2704849255047022, 2.8930292143914746,
      -2.1749890539050565, 1.1984732663460997, 1.4126303279048156,
      -0.5225852457206551, -2.045312909364427, -0.3167714096217844,
      -0.4521990248670761, -2.4759249017676592, -1.3069857872352701,
      2.9057015243796163, 0.26965942666471293, -1.0044778815549862,
      -0.4750916847904745, 1.7826201926165708, -1.6774244638842495],
     [-6.125838239119263, -6.876323681884533, -3.7309982518264846,
      -0.441271113441288, 0.5491008267774832, -0.9081029085216656]),
    ((0, 0.25, 0.75), (-2.7011678268971564, -2.5174925969764312),
     [-0.6596216606194263, 0.5799158909392594, 2.4299603339699027,
      -0.6253675706237014, -0.7649561694621227, 0.9723455032595445,
      -0.08115546256859343, -0.07667394104040429, -0.01461961552783685,
      -1.0644651457774206, -1.7905653997180164, -0.7057838762623747,
      2.9057015243796163, 0.26965942666471293, -1.0044778815549862,
      -0.4750916847904745, 1.7826201926165708, -1.6774244638842495],
     [-4.0266165379476835, -3.779688029670287, -3.1083020879190855,
      -0.08289702677690286, 0.5383796939387192, 0.1526524759636471]),
    ((0.5, 0.25, 0.75), (-4.047721983540996, -3.8262086958074706),
     [-0.05775210769184491, 0.7582476103252096, 2.5748548559709876,
      -1.1335999219065471, -0.061537573360143594, 0.9757098838626246,
      -0.22411950368982528, -0.9670444809028669, -0.13653894365426103,
      -1.0151383063009245, -1.7819451753434832, -0.7321234507401153,
      2.9057015243796163, 0.26965942666471293, -1.0044778815549862,
      -0.4750916847904745, 1.7826201926165708, -1.6774244638842495],
     [-4.73867876396763, -4.834683676762566, -3.1886306210969133,
      -0.3901841526780466, 0.3912323035771233, -0.0565052076134117]),
]
# fmt: on


@pytest.mark.parametrize("weights, energies, forces, virial", _PINS)
@pytest.mark.parametrize("shift", [False, True])
def test_sdk_mixed_periodic_table(weights, energies, forces, virial, shift):
    pair = atv.potentials.pair.SDK(
        {
            (0, 0): [0.85, 1.00],
            (1, 0): ("lj12_4", 1.10, 0.97, 2.65),
            (0, 2): ("lj12_5", 0.93, 1.04, 2.8),
            (1, 1): ("lj12_6", 1.20, 1.01, 3.15),
            (1, 2): ("lj12_6", 0.78, 0.96),
            (2, 2): ("lj12_4", 1.03, 0.99, 2.1),
        },
        cutoff=3.0,
        shift=shift,
        special=weights,
    )
    assert pair.cutoff == 3.15
    frame = _evaluate(
        [
            [11.60, 4.00, 4.10],
            [0.68, 4.32, 4.36],
            [0.80, 5.45, 4.55],
            [11.77, 5.27, 5.10],
            [10.67, 4.43, 4.90],
            [0.38, 3.29, 5.20],
        ],
        [0, 1, 2, 0, 1, 2],
        pair,
        [(0, 1), (1, 2), (2, 3)],
    )
    for key in ("energy", "energy_pair"):
        assert frame.meta[key] == pytest.approx(energies[shift], rel=1e-8, abs=0)
    atoms = frame["atoms"]
    actual = np.column_stack([atoms["f" + k] for k in "xyz"])[np.argsort(atoms["tag"])]
    np.testing.assert_allclose(actual.ravel(), forces, rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], virial, rtol=1e-8, atol=0)


@pytest.mark.parametrize("n,m", [(9, 6), (12, 4), (12, 5), (12, 6)])
def test_sdk_labeled_well_minimum(n, m):
    # The stationary point of the normalized n-m law has energy -epsilon.
    radius = 1.1 * (n / m) ** (1 / (n - m))
    pair = atv.potentials.pair.SDK({(0, 0): (f"lj{n}_{m}", 1.7, 1.1)}, 3.0)
    frame = _evaluate([[3, 4, 5], [3 + radius, 4, 5]], [0, 0], pair)
    for key in ("energy", "energy_pair"):
        assert frame.meta[key] == pytest.approx(-1.7, rel=1e-8, abs=0)
    # Absolute bound for analytic zeros in reduced units.
    for key in ("fx", "fy", "fz"):
        np.testing.assert_allclose(frame["atoms"][key], 0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(frame.meta["stress"], 0, atol=1e-12, rtol=0)


def test_sdk_rejects_unknown_label():
    with pytest.raises(ValueError, match="lj12_5"):
        atv.potentials.pair.SDK({(0, 0): ("lj12_7", 1, 1)}, 3)
