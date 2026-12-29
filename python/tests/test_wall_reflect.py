"""Public fixed-face registration and drift semantics."""

import gc

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_MD")

from atomiverse.md import MD, FixEfield, FixWallReflect


def test_constructor_rejects_nonfinite_plane():
    with pytest.raises(ValueError, match="wall_pos"):
        FixWallReflect(axis=1, side=-1, wall_pos=np.nan)


def test_set_observer_rejects_nonlocal_device():
    driver = MD(units="lj")
    driver._device = "cuda"  # Exercise dispatch without constructing a GPU driver.
    with pytest.raises(ValueError, match="local CPU"):
        driver.set_observer(FixWallReflect(0, 1, 1))


def test_run_keeps_temporary_face_across_exact_contact():
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for key, value in zip(
        ("x", "y", "z", "vx", "vy", "vz", "mass"),
        (0.75, 0, 0, 1, 0.5, 0, 1),
        strict=True,
    ):
        atoms.insert(key, np.array([value], dtype=float))
    atoms.insert("type_id", np.ones(1, dtype=np.uint32))
    atoms.insert("charge", np.zeros(1))
    frame["atoms"] = atoms
    driver = MD(dt=0.25, units="lj")
    driver.set_evaluator(FixEfield(0, 0, 0))
    driver.set_observer(FixWallReflect(axis=0, side=1, wall_pos=1))
    gc.collect()
    for steps, x, vx, y in [(0, 0.75, 1, 0), (1, 1, 1, 0.125), (1, 0.75, -1, 0.25)]:
        driver.run(frame, steps)
        assert [frame["atoms"][k][0] for k in ("x", "vx", "y", "vy")] == [x, vx, y, 0.5]


def test_run_rejects_open_axis_without_wall(argon_frame, n_atoms):
    argon_frame.box = molpy.Box.cube(8, pbc=[True, True, False])
    argon_frame["atoms"].insert("charge", np.zeros(n_atoms))
    driver = MD(dt=0.001, units="lj")
    driver.set_evaluator(FixEfield(0, 0, 0))
    with pytest.raises(RuntimeError, match="requires periodicity"):
        driver.run(argon_frame, 0)


def test_run_slab_preserves_open_axis_and_lateral_images():
    from atomiverse.neighbor import NeighborList

    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(8, pbc=[True, True, False])
    atoms = molpy.Block()
    for name, values in zip(
        ("x", "y", "z", "vx", "vy", "vz", "mass"),
        (
            [0.5, 7.5, 0.5],
            [2] * 3,
            [0.5, 0.5, 7.5],
            [0] * 3,
            [0] * 3,
            [0, 0, 1],
            [1] * 3,
        ),
        strict=True,
    ):
        atoms.insert(name, np.array(values, dtype=float))
    atoms.insert("type_id", np.ones(3, dtype=np.uint32))
    frame["atoms"] = atoms
    sim = MD(dt=1 / 128, units="lj")
    sim.set_neighbor(NeighborList(2.5, 0.3))
    sim.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2.5))
    sim.set_observer(FixWallReflect(2, 1, 7.5))
    sim.run(frame, 1)
    # The lateral pair at r=sigma contributes +24 to atom one's x force.
    assert frame["atoms"]["x"][0] == 0.5 + 12 / 128**2
    assert frame["atoms"]["z"][2] == 7.5 - 1 / 128
    np.testing.assert_array_equal(frame.box.pbc, [True, True, False])
    sim.run(frame, 1)
    assert frame["atoms"]["vz"][2] == -1
    frame.box = molpy.Box.cube(8)
    with pytest.raises(ValueError, match="nonperiodic"):
        sim.run(frame, 0)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_run_ewald_slab_allows_only_z_walls(argon_frame, n_atoms, axis):
    from atomiverse.longrange import Ewald2D
    from atomiverse.neighbor import NeighborList

    argon_frame.box = molpy.Box.cube(8, pbc=[d != axis for d in range(3)])
    charges = np.zeros(n_atoms)
    charges[:2] = [1, -1]
    argon_frame["atoms"].insert("charge", charges)
    driver = MD(dt=0.001, units="lj")
    driver.set_neighbor(NeighborList(3, 0.2))
    driver.set_evaluator(Ewald2D(1.5, 3))
    driver.set_observer(FixWallReflect(axis, -1, 0))
    if axis == 2:
        driver.run(argon_frame, 0)
        assert np.isfinite(argon_frame.meta["energy"])
    else:
        with pytest.raises(ValueError, match="Ewald2D: make x and y periodic"):
            driver.run(argon_frame, 0)


@pytest.mark.parametrize(
    "solver",
    [
        "KSpaceEwald",
        pytest.param("KSpacePME", marks=needs("ATV_BUILD_KSPACE")),
        pytest.param("KSpacePPPM", marks=needs("ATV_BUILD_KSPACE")),
        pytest.param("PairLJPME", marks=needs("ATV_BUILD_KSPACE")),
    ],
)
def test_run_rejects_periodic_reciprocal_solver_on_open_z(solver):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(10, pbc=[True, True, False])
    atoms = molpy.Block()
    for key in ("x", "y"):
        atoms.insert(key, np.full(2, 5.0))
    atoms.insert("z", np.array([0.25, 9.75]))
    for key in ("vx", "vy", "vz"):
        atoms.insert(key, np.zeros(2))
    atoms.insert("mass", np.ones(2))
    atoms.insert("charge", np.array([1.0, -1.0]))
    atoms.insert("type_id", np.zeros(2, dtype=np.uint32))
    frame["atoms"] = atoms
    driver = MD(dt=0.001, units="lj")
    driver.set_neighbor(atv.neighbor.NeighborList(4, 0.3))
    if solver == "PairLJPME":
        rows = [atv.potentials.pair.LJTypeCoeff(0, 0, 1, 1)]
        driver.set_evaluator(atv.longrange.PairLJPME(rows, 4, 1, (12, 12, 12)))
    else:
        driver.set_evaluator(atv.longrange.CoulLong(1, 4))
        if solver == "KSpaceEwald":
            driver.set_evaluator(atv.longrange.KSpaceEwald(1, accuracy=1e-10))
        else:
            driver.set_evaluator(getattr(atv.longrange, solver)(1, 1, 5))
    driver.set_observer(FixWallReflect(2, -1, 0))
    with pytest.raises(ValueError, match="requires periodic x, y and z"):
        driver.run(frame, 0)
