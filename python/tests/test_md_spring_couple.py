"""Two mobile centers of mass through the public Verlet driver."""

from pathlib import Path

import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

import atomiverse as atv
import molpy
import numpy as np

# LAMMPS 22 Jul 2025, LJ, atomic, periodic cells and initial values below.
# A id 1 2, B id 2 3 (prism) or 3 4 (cube). Pair zero 3, skin 0.003,
# nve dt 0.002, fix c A spring couple B 2.5 0.5 NULL -1 r0, energy yes,
# norm no. Rows indexed by crossing, r0 (1,9), step (run 0,1,1 or run 2).
# PE = f_c, f_c[1:4], compute com A and B, then image, x, v, f by tag.
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/spring_couple.npy")


@pytest.mark.parametrize("crossing", [False, True])
@pytest.mark.parametrize("r0", [1, 9])
@pytest.mark.parametrize("chunks", [(0, 1, 1), (2,)])
def test_run_matches_coupled_groups(crossing, r0, chunks):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = (
        molpy.Box.cube(16) if crossing else molpy.Box(molpy.core.Cell.matrix([[16, 2, 1], [0, 16, -1], [0, 0, 16]]))
    )
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(4, 0, -1, dtype=np.int32))
    atoms.insert("type_id", np.array([1, 3, 2, 1], dtype=np.uint64))
    atoms.insert("group_mask", np.array([2, 2, 1, 1] if crossing else [0, 2, 3, 1], dtype=np.uint64))
    atoms.insert("mass", np.array([1.0, 3.0, 2.0, 1.0]))
    for axis, pos in zip(
        "xyz", ([9.0, 7.0, 4.0, 15.999 if crossing else 2.0], [9.0, 6.0, 5.0, 2.0], [9.0, 5.0, 3.0, 2.0]), strict=True
    ):
        atoms.insert(axis, np.array(pos))
        atoms.insert("v" + axis, np.array([0.0, 0.0, 0.0, 2.0 if crossing and axis == "x" else 0.0]))
        atoms.insert("i" + axis, np.array([0, int(not crossing and axis == "y"), 0, 0], dtype=np.int32))
    frame["atoms"] = atoms
    sim = atv.md.MD(units="lj")
    sim.enable_profiling("off")
    sim.set_integrator(atv.md.integrator.VelocityVerlet(0.002))
    sim.set_neighbor(atv.neighbor.NeighborList(3.0, 0.003))
    spring = atv.md.FixSpringCouple(2.5, 1, 2, (0.5, None, -1), r0)
    sim.set_evaluator(spring)
    step = 0
    for n in chunks:
        sim.run(frame, n)
        step += n
        pin = _PINS[int(crossing), int(r0 == 9), step]
        atoms = frame["atoms"]
        order = np.argsort(atoms["tag"])
        np.testing.assert_array_equal(atoms["tag"][order], [1, 2, 3, 4])
        image, x, v, f = (
            np.column_stack([atoms[prefix + axis][order] for axis in "xyz"]) for prefix in ("i", "", "v", "f")
        )
        np.testing.assert_array_equal(image.ravel(), pin[11:23])
        state = np.r_[spring.com_a, spring.com_b, x.ravel(), v.ravel()]
        expected = np.r_[pin[5:11], pin[23:47]]
        assert np.isfinite(state).all()
        assert np.all(np.abs(state - expected) <= 1e-8 * np.maximum(1, np.abs(expected)))
        loads = np.r_[
            frame.meta["energy"], spring.last_energy, spring.force, spring.signed_force, spring.reaction, f.ravel()
        ]
        reference = np.r_[pin[0], pin[:5], -pin[1:4], pin[47:]]
        assert np.isfinite(loads).all()
        assert np.all(np.abs(loads - reference) <= np.where(reference == 0, 1e-10, 1e-8 * np.abs(reference)))
        np.testing.assert_allclose(f.sum(axis=0), 0, atol=1e-10)


def test_run_refreshes_group_before_next_half_kick(argon_frame):
    atoms = argon_frame["atoms"]
    atoms["mass"][:] = 1
    atoms["x"][:3] = [1, 3, 5]
    atoms.insert("group_mask", np.array([1, 2, 0, 0, 0, 0, 0, 0], dtype=np.uint64))
    sim = atv.md.MD(units="lj")
    sim.set_integrator(atv.md.integrator.VelocityVerlet(0.25))
    sim.set_evaluator(atv.md.FixSpringCouple(1, 1, 2, (0, None, None), r0=2))
    sim.run(argon_frame, 1)

    # Move B from x=3 (equilibrium) to x=5. The initial load is 2, so
    # each selected atom drifts by dt², leaving a load of 1.875.
    argon_frame["atoms"]["group_mask"][1:3] = [0, 2]
    sim.run(argon_frame, 1)
    atoms = argon_frame["atoms"]
    np.testing.assert_array_equal(atoms["x"][:3], [1.0625, 3, 4.9375])
    np.testing.assert_array_equal(atoms["vx"][:3], [0.484375, 0, -0.484375])


def test_set_evaluator_attaches_exclusively():
    spring = atv.md.FixSpringCouple(K=2.5, group_a=1, group_b=2, offset=(0.5, None, -1))
    assert (spring.device, spring.K, spring.group_a, spring.group_b, tuple(spring.offset), spring.r0) == (
        "cpu",
        2.5,
        1,
        2,
        (0.5, None, -1),
        0.0,
    )
    for name in (
        "device",
        "K",
        "group_a",
        "group_b",
        "offset",
        "r0",
        "com_a",
        "com_b",
        "force",
        "reaction",
        "signed_force",
        "last_energy",
    ):
        with pytest.raises(AttributeError):
            setattr(spring, name, getattr(spring, name))
    first, second = atv.md.MD(units="lj"), atv.md.MD(units="lj")
    first.set_evaluator(spring)
    for driver in (first, second):
        with pytest.raises(ValueError, match="already attached"):
            driver.set_evaluator(spring)
