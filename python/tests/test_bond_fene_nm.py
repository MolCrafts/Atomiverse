"""Generalized FENE bonds in both local drivers."""

import atomiverse as atv
import numpy as np
import pytest
from test_bond_harmonic_restrain import _chain

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0). units lj, atom_style bond,
# periodic 12 x 13 x 14, mass 1, bond_style fene/nm, coefficients below in
# one-based type order. pair_style zero 2.5 or unshifted lj/cut 2.5 (1, 1),
# special_bonds lj/coul 0 1 1, neighbor 0.3 bin. run 0, thermo_modify norm no.
# pe, ebond, epair, gather_atoms f by tag, pressure NULL virial times volume.
_TABLES = {"K": [30, 18], "R0": [1.5, 1.8], "E0": [1, 0.7], "r0": [1, 1.2], "n": [14, 9.5], "m": [7, 4.25]}


def _run(md, xyz, types, lj=False):
    frame = _chain(xyz, types)
    frame["atoms"].insert("type_id", np.zeros(len(xyz), dtype=np.uint64))
    driver = (atv.md.MD if md else atv.Evaluate)(device="cpu", units="lj")
    driver.set_evaluator(atv.potentials.bond.FeneNM(**_TABLES))
    if lj:
        driver.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
        driver.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2.5, s12=0, s13=1, s14=1, energy_shift=False))
    if md:
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        driver.set_thermo(1, keywords=["pe", "press"])
        driver.run(frame, 0)
    else:
        driver.run(frame)
    atoms = frame["atoms"]
    forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])[np.argsort(atoms["tag"])]
    return np.r_[
        frame.meta["energy"], frame.meta["energy_bond"], frame.meta["energy_pair"], forces.ravel(), frame.meta["stress"]
    ]


@pytest.mark.parametrize("md", [False, True])
@pytest.mark.parametrize(
    "lj,expected",
    [
        (
            False,
            [
                45.99072399712714,
                45.99072399712714,
                0,
                25.40949239608316,
                16.939661597388774,
                8.469830798694387,
                2.4322076220909032,
                -27.38029910420405,
                1.970806708120886,
                -10.902038420785289,
                35.85012990289843,
                -18.91046830550966,
                -16.939661597388774,
                -25.40949239608316,
                8.469830798694387,
                -55.368650113930826,
                -31.442189160812486,
                -8.150154464402922,
                -14.968854889267886,
                -12.558095206488868,
                6.032696764729324,
            ],
        ),
        (
            True,
            [
                45.61196311877976,
                45.99072399712714,
                -0.3787608783473809,
                25.727843047985854,
                16.975780605219846,
                8.575499654756822,
                3.3518961370009883,
                -27.150376975476526,
                2.047447417696727,
                -11.178243094698216,
                35.83040099761894,
                -19.009112831907135,
                -17.901496090288628,
                -25.655804627362258,
                8.386165759453585,
                -57.32636951612055,
                -31.545217411977873,
                -8.224021505722684,
                -15.385141397339332,
                -12.861488933794371,
                5.985479644381858,
            ],
        ),
    ],
)
def test_periodic_chain(md, lj, expected):
    xyz = [(11.5, 2, 3), (0.25, 2.5, 3.25), (1.25, 2.125, 3.625), (1.75, 2.875, 3.375)]
    actual = _run(md, xyz, [0, 1, 0], lj)
    if not lj:
        assert actual[2] == 0
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0)


@pytest.mark.parametrize("md", [False, True])
@pytest.mark.parametrize(
    "r,energy,fx,xx",
    [
        (0.9375, 16.043242298164717, 32.75515481875391, -30.70795764258179),
        (0.9999847412109375, 18.83697599359163, 53.996362093210244, -53.99553817411092),
        (1, 19.837799940446516, 54, -54),
        (1.0000152587890625, 19.83862393140092, 54.002142396347665, -54.00296640364741),
        (1.48, 122.54725983804241, 1676.1744966443305, -2480.7382550336097),
        (1.49, 132.03077643319992, 2235.0000000000005, -3330.1500000000015),
        (1.5, 132.03077643319992, 2250, -3375),
        (1.55, 132.03077643319992, 2324.9999999999995, -3603.749999999999),
        (1.64, 132.03077643319992, 2459.9999999999995, -4034.3999999999987),
    ],
)
def test_dimer_join_and_extension(md, r, energy, fx, xx):
    actual = _run(md, [(3, 4, 5), (3 + r, 4, 5)], [0])
    expected = np.array([energy, energy, 0, fx, 0, 0, -fx, 0, 0, xx, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(actual[expected == 0], 0)
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0)


@pytest.mark.parametrize("md", [False, True])
def test_fatal_extension(md):
    # Same deck, r = 1.66 gives "Bad FENE bond".
    with pytest.raises(RuntimeError, match="overstretched"):
        _run(md, [(3, 4, 5), (4.66, 4, 5)], [0])


@pytest.mark.parametrize("name", _TABLES)
def test_read_only_coefficients(name):
    term = atv.potentials.bond.FeneNM(**_TABLES)
    values = getattr(term, name)
    assert values == _TABLES[name]
    values.clear()
    assert getattr(term, name) == _TABLES[name]
    with pytest.raises(AttributeError):
        setattr(term, name, values)
