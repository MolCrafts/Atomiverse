"""Nonlinear spring energies, forces and virials in reduced units."""

import atomiverse as atv
import numpy as np
import pytest
from test_bond_harmonic_restrain import _chain


@pytest.mark.parametrize("md", [False, True])
@pytest.mark.parametrize("lj", [False, True])
def test_run_periodic_chain(md, lj):
    # LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, box 12 x 13 x 14,
    # bond_style nonlinear, bond_coeff 1 2 0.75 0.5 and 2 3.5 1.25 0.75.
    # pair_style zero 3 or lj/cut 2.5 with pair_coeff * * 1 1, special_bonds lj/coul 1 1 1.
    # thermo_modify norm no, run 0. pe, ebond, gather_atoms f by tag and
    # compute pressure NULL virial * vol (also NULL bond * vol without LJ).
    xyz = [(0.25, 1.125, 2.25), (11.5, 1.625, 1.875), (10.875, 1.375, 2.375)]
    ebond = 2.022268274233205
    driver = (atv.md.MD if md else atv.Evaluate)(device="cpu", units="lj")
    driver.set_evaluator(atv.potentials.bond.Nonlinear(epsilon=[2, 3.5], r0=[0.75, 1.25], lambda_=[0.5, 0.75]))
    if lj:
        driver.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
        driver.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2.5, energy_shift=False))
        energy = 23.878227451698862
        forces = [
            [22.549081810039183, -15.81860496316402, 12.2323367332189],
            [275.36721387556685, 135.92818374517194, -251.71472827554294],
            [-297.91629568560603, -120.10957878200792, 239.48239154232405],
        ]
        virial = [
            203.10949616103295,
            37.936697177083964,
            124.32832204611911,
            63.20453301638185,
            -140.50224216403825,
            -65.9867662521905,
        ]
    else:
        energy = ebond
        forces = [
            [-4.3986153291103856, 2.9324102194069237, -2.1993076645551928],
            [12.20994791846286, 0.19212281633406558, -4.049758406926786],
            [-7.811332589352473, -3.1245330357409893, 6.249066071481979],
        ]
        virial = [
            1.5831213715125063,
            -0.6850718507682145,
            2.299792661532792,
            4.152140811893311,
            -5.5551470430926315,
            -0.46261268559289825,
        ]
    if md:
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        driver.set_thermo(1, keywords=["pe", "press"])
    for order in ([0, 1, 2], [2, 0, 1]):
        frame = _chain(xyz, [0, 1], order)
        frame["atoms"].insert("type_id", np.zeros(3, dtype=np.uint32))
        if md:
            driver.run(frame, 0)
        else:
            driver.run(frame)
        actual = np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])
        np.testing.assert_allclose(actual[np.argsort(order)], forces, rtol=1e-8, atol=0)
        np.testing.assert_allclose(frame.meta["stress"], virial, rtol=1e-8, atol=0)
        np.testing.assert_allclose(
            [frame.meta["energy"], frame.meta["energy_bond"]], [energy, ebond], rtol=1e-8, atol=0
        )


@pytest.mark.parametrize("name", ["epsilon", "r0", "lambda_"])
def test_coefficients_are_read_only(name):
    tables = {"epsilon": [-2.0, 3.5], "r0": [0.0, 1.25], "lambda_": [0.3, 0.75]}
    bond = atv.potentials.bond.Nonlinear(**tables)
    values = getattr(bond, name)
    assert values == tables[name]
    values[0] = 42.0
    assert getattr(bond, name) == tables[name]
    with pytest.raises(AttributeError):
        setattr(bond, name, values)


def test_run_on_both_sides_of_each_pole():
    # LAMMPS 22 Jul 2025 Update 4, same zero-pair deck as above with one
    # type-2 dimer at (3,4,5), (3+r,4,5). Columns are r, pe = ebond,
    # fx on atom 1 and compute pressure NULL bond xx times volume.
    h = 2**-16
    samples = [
        (1.25, 0, 0, 0),
        (1, 0.4375, -3.9375, 3.9375),
        (1.5, 0.4375, 3.9375, -5.90625),
        (0.5 + h, 86013.37500890106, -5637144575.416655, 2818658303.7083187),
        (2 - h, 86013.37500890106, 5637144575.416656, -11274203134.83332),
        (0.5 - h, -86018.62500890087, -5637144575.416678, 2818486271.708348),
        (2 + h, -86018.62500890087, 5637144575.416679, -11274375166.83335),
    ]
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_evaluator(atv.potentials.bond.Nonlinear([2, 3.5], [0.75, 1.25], [0.5, 0.75]))
    frame = _chain([(3, 4, 5), (4, 4, 5)], [1])
    for r, energy, fx, xx in samples:
        frame["atoms"].insert("x", np.array([3.0, 3.0 + r]))
        driver.run(frame)
        forces = np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])
        np.testing.assert_allclose([frame.meta["energy"], frame.meta["energy_bond"]], energy, rtol=1e-8, atol=0)
        np.testing.assert_allclose(forces, [[fx, 0, 0], [-fx, 0, 0]], rtol=1e-8, atol=0)
        np.testing.assert_allclose(frame.meta["stress"], [xx, 0, 0, 0, 0, 0], rtol=1e-8, atol=0)
