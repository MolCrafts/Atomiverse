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
