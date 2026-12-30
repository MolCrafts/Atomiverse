"""Public Table bond construction and native component lifetime."""

import gc

import atomiverse as atv
import molpy
import numpy as np
import pytest
from atomiverse.driver import Evaluate
from atomiverse.md import MD
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.potentials.bond import Table


def test_constructor_rejects_incomplete_tables():
    assert atv.potentials.bond.Table is Table
    with pytest.raises(ValueError, match="matching"):
        Table([[1, 2]], [], [[1, 2]], 5)


@pytest.mark.parametrize("driver_type", [Evaluate, MD])
def test_set_evaluator_retains_temporary(driver_type, bonded_frame):
    driver = driver_type(device="cpu", units="lj")
    driver.set_evaluator(Table([[1, 2]], [[2, 1]], [[3, 1]], 5, fp=[None]))
    gc.collect()
    if driver_type is MD:
        driver.set_integrator(VelocityVerlet(0.001))
        driver.run(bonded_frame, 0)
    else:
        driver.run(bonded_frame)
    assert bonded_frame.meta["energy_bond"] == pytest.approx(2)


@pytest.mark.parametrize("driver_type", [atv.Evaluate, atv.md.MD])
def test_run_spline_periodic_chain(driver_type):
    # LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, pair_style zero 3,
    # bond_style table spline 7. Rows A and B below, one-based bond types 1,2,1.
    # run 0 pre yes post no, thermo_modify norm no. pe, ebond, gather_atoms f
    # in ID order, and volume * compute pressure NULL bond (xx yy zz xy xz yz).
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box(molpy.core.Cell.matrix(np.diag([12.0, 13.0, 14.0]).tolist()))
    atoms = molpy.Block()
    atoms.insert("x", np.array([0.25, 11.5, 10.25, 7.9375]))
    atoms.insert("y", np.array([1.125, 1.625, 1.375, 1.375]))
    atoms.insert("z", np.array([2.25, 1.875, 2.5, 2.5]))
    atoms.insert("mass", np.ones(4))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    bonds.insert("atomi", np.arange(3, dtype=np.uint32))
    bonds.insert("atomj", np.arange(1, 4, dtype=np.uint32))
    bonds.insert("type_id", np.array([0, 1, 0], dtype=np.uint32))
    frame["bonds"] = bonds
    driver = driver_type(device="cpu", units="lj")
    driver.set_evaluator(
        atv.potentials.bond.Table(
            [[0.5, 0.83, 1.20, 1.82, 2.50], [0.50, 1.07, 1.61, 2.50]],
            [[1.5, 0.42, 0.1, 0.63, 2.65], [1.85, 0.45, 0.28, 2.2]],
            [[4.2, 2.0, 0.25, -1.7, -4.5], [4.0, 1.25, -0.8, -3.5]],
            points=7,
            fp=[(-9.25, -3.75), None],
            interpolation="spline",
        )
    )
    if driver_type is atv.md.MD:
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        driver.run(frame, 0)
    else:
        driver.run(frame)
    for key in ("energy", "energy_bond"):
        assert frame.meta[key] == pytest.approx(2.317347973669443, rel=1e-8, abs=0)
    forces = np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])
    np.testing.assert_allclose(
        forces,
        [
            [0.9597350210010953, -0.6398233473340635, 0.47986751050054766],
            [-1.0863963950823698, 0.6144910725178087, -0.41653682345991044],
            [-3.614495324042806, 0.025332274816254892, -0.06333068704063723],
            [3.7411566981240805, 0.0, 0.0],
        ],
        rtol=1e-8,
        atol=0,
    )
    np.testing.assert_array_equal(forces[-1, 1:], 0)
    np.testing.assert_allclose(
        frame.meta["stress"],
        [
            -8.089950316262708,
            0.313578604962968,
            0.1403686370373071,
            -0.5115328540208662,
            0.4390639916762073,
            -0.2241010834901145,
        ],
        rtol=1e-8,
        atol=0,
    )


def test_interpolation_is_read_only():
    args = ([[1.0, 2.0]], [[1.0, 4.0]], [[-2.0, -4.0]], 5, [None])
    assert Table(*args).interpolation == "linear"
    table = Table(*args, interpolation="spline")
    assert table.interpolation == "spline"
    with pytest.raises(AttributeError):
        table.interpolation = "linear"
    with pytest.raises(ValueError, match="interpolation"):
        Table(*args, interpolation="cubic")
