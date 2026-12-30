"""MM3 bond stretches in physical run units."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from test_pair_mirrors import _frame


@pytest.mark.parametrize("units, a", [("metal", 1.0), ("nano", 0.1)])
def test_periodic_chain(units, a):
    # LAMMPS 22 Jul 2025 Update 4, bond_style mm3, pair_style zero 3*a, run 0.
    # Coordinates, box and rows below (types 1,2). Both unit decks give this
    # pe = ebond, a * fx of the first atom and pressure NULL bond xx * vol/nktv2p
    # (nktv2p = 1.6021765e6 in metal, 1 in nano) to the digits shown.
    xyz = a * np.array([[0.25, 1.125, 2.25], [11.5, 1.625, 1.875], [10.875, 1.375, 2.375]])
    frame = _frame(xyz - 10, [0] * 3, None, bonds=[(0, 1), (1, 2)])
    frame.meta["units_style"] = units
    frame.box = molpy.Box(molpy.core.Cell.matrix((a * np.diag([12, 13, 14])).tolist()))
    frame["bonds"].insert("type_id", np.arange(2, dtype=np.uint64))
    driver = atv.Evaluate(device="cpu", units=units)
    driver.set_evaluator(atv.potentials.bond.MM3(K=[2 / a**2, 3.5 / a**2], r0=[0.75 * a, 1.25 * a]))
    driver.run(frame)
    np.testing.assert_allclose([frame.meta["energy"], frame.meta["energy_bond"]], 1.65814746526228, rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame["atoms"]["fx"][0], -0.36360139009038 / a, rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"][0], 4.90436663473039, rtol=1e-8, atol=0)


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
