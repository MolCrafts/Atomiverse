"""MM3 bond stretches in physical run units."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from test_pair_mirrors import _frame


@pytest.mark.parametrize("md", [False, True])
@pytest.mark.parametrize("units, a", [("metal", 1.0), ("nano", 0.1)])
def test_periodic_chain(md, units, a):
    # LAMMPS 22 Jul 2025 Update 4, bond_style mm3, pair_style zero 3*a, run 0.
    # Coordinates, box and rows below (types 1,2). Both unit decks give these
    # pe, ebond, a*gather_atoms("f") and pressure NULL bond * vol/nktv2p
    # (nktv2p = 1.6021765e6 in metal, 1 in nano) to the digits shown.
    energy = 1.65814746526228
    forces = np.array(
        [
            [-0.36360139009038, 0.24240092672692, -0.18180069504519],
            [8.64690967376746, 3.07092238674391, -6.44484593189648],
            [-8.28330828367708, -3.31332331347083, 6.62664662694166],
        ]
    )
    virial = [
        4.90436663473039,
        0.70713036500425,
        3.24514805282889,
        2.25262776596446,
        -4.27800466312243,
        -1.56576130921282,
    ]
    xyz = a * np.array([[0.25, 1.125, 2.25], [11.5, 1.625, 1.875], [10.875, 1.375, 2.375]])
    frame = _frame(xyz - 10, [0] * 3, None, bonds=[(0, 1), (1, 2)])
    frame.meta["units_style"] = units
    frame.box = molpy.Box(molpy.core.Cell.matrix((a * np.diag([12, 13, 14])).tolist()))
    frame["bonds"].insert("type_id", np.arange(2, dtype=np.uint64))
    driver = (atv.md.MD if md else atv.Evaluate)(device="cpu", units=units)
    driver.set_evaluator(atv.potentials.bond.MM3(K=[2 / a**2, 3.5 / a**2], r0=[0.75 * a, 1.25 * a]))
    if md:
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        driver.set_thermo(1, keywords=["pe", "press"])
        driver.run(frame, 0)
    else:
        driver.run(frame)
    actual = np.column_stack([frame["atoms"]["f" + k] for k in "xyz"])
    np.testing.assert_allclose(actual, forces / a, rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], virial, rtol=1e-8, atol=0)
    np.testing.assert_allclose([frame.meta["energy"], frame.meta["energy_bond"]], energy, rtol=1e-8, atol=0)


@pytest.mark.parametrize("name", ["K", "r0"])
def test_coefficients_are_read_only(name):
    tables = {"K": [2.0, 3.5], "r0": [0.0, 1.25]}
    bond = atv.potentials.bond.MM3(**tables)
    snapshot = getattr(bond, name)
    assert snapshot == tables[name]
    snapshot[0] = 42.0
    assert getattr(bond, name) == tables[name]
    with pytest.raises(AttributeError):
        setattr(bond, name, snapshot)


def test_dimer_compression_extension_and_coincidence():
    # LAMMPS 22 Jul 2025 Update 4, metal, pair_style zero 3, bond_style mm3,
    # bond_coeff 1 2 1. At (3,4,5), (3+r,4,5), run 0 gives r, pe = ebond,
    # fx on atom 1 and pressure NULL bond xx * volume / 1.6021765e6.
    samples = [
        (0.75, 0.2343212890625, -2.430390625, 1.82279296875),
        (1.25, 0.0749462890625, 0.517890625, -0.6473632812500001),
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 14.68625, 0.0, 0.0),
    ]
    frame = _frame([(-7, -6, -5), (-6, -6, -5)], [0, 0], None, bonds=[(0, 1)])
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box(molpy.core.Cell.matrix(np.diag([12.0, 13.0, 14.0]).tolist()))
    driver = atv.Evaluate(device="cpu", units="metal")
    driver.set_evaluator(atv.potentials.bond.MM3([2.0], [1.0]))
    energies = []
    for r, energy, fx, xx in samples:
        frame["atoms"].insert("x", np.array([3.0, 3.0 + r]))
        driver.run(frame)
        forces = np.column_stack([frame["atoms"]["f" + k] for k in "xyz"])
        actual = np.r_[frame.meta["energy"], frame.meta["energy_bond"], forces.ravel(), frame.meta["stress"]]
        expected = np.array([energy, energy, fx, 0, 0, -fx, 0, 0, xx, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(actual[expected == 0], 0)
        np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0)
        energies.append(frame.meta["energy_bond"])

    # Separate the cubic and quartic terms of the MM3 stretch (Allinger et al., 1989).
    compressed, extended = energies[:2]
    h = 0.25
    assert (extended - compressed) / 2 == pytest.approx(-2 * 2.55 * h**3, rel=1e-8, abs=0)
    assert (extended + compressed) / 2 - 2 * h**2 == pytest.approx(2 * 7 * 2.55**2 / 12 * h**4, rel=1e-8, abs=0)
