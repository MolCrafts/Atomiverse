"""Squared-distance bonds through the public Frame interface."""

import atomiverse as atv
import molpy
import numpy as np
import pytest


def test_run_periodic_shared_endpoint():
    # LAMMPS 22 Jul 2025 Update 4, units lj, pair_style zero 3, bond_style gromos.
    # Input below with one-based bond types. run 0, thermo_modify norm no,
    # pe, ebond, gather_atoms f and compute pressure NULL bond times volume.
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box(molpy.core.Cell.matrix(np.diag([12.0, 13.0, 14.0]).tolist()))
    atoms = molpy.Block()
    atoms.insert("x", np.array([0.25, 11.5, 10.875]))
    atoms.insert("y", np.array([1.125, 1.625, 1.375]))
    atoms.insert("z", np.array([2.25, 1.875, 2.375]))
    atoms.insert("mass", np.ones(3))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    bonds.insert("atomi", np.array([0, 1], dtype=np.uint32))
    bonds.insert("atomj", np.array([1, 2], dtype=np.uint32))
    bonds.insert("type_id", np.array([0, 1], dtype=np.uint32))
    frame["bonds"] = bonds
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_evaluator(atv.potentials.bond.SquaredDistance(K=[2, 3.5], r0=[0.75, 1.25]))
    driver.run(frame)
    for key in ("energy", "energy_bond"):
        assert frame.meta[key] == pytest.approx(2.8900146484375, rel=1e-8, abs=0)
    forces = np.column_stack([np.asarray(frame["atoms"][k]) for k in ("fx", "fy", "fz")])
    np.testing.assert_allclose(
        forces,
        [[-2.34375, 1.5625, -1.171875], [9.86328125, 1.4453125, -4.84375], [-7.51953125, -3.0078125, 6.015625]],
        rtol=1e-8,
        atol=0,
    )
    np.testing.assert_allclose(
        frame.meta["stress"],
        [2.94189453125, -0.029296875, 2.568359375, 3.0517578125, -4.638671875, -0.91796875],
        rtol=1e-8,
        atol=0,
    )
