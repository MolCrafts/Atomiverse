"""LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, pair_style zero 2.5.

Periodic box and atoms below, nve dt 0.01, fix pull A smd cvel 2.5 -0.4 couple B
auto 1 NULL 0.125. Rows give compute com for A and B, extract_fix vector 1..7 and
unnormalized pe plus the frozen spring energy. Outside the guard U=|F|²/(2K).
Continued runs use pre no. Forces are the pinned A load times the signed mass fractions.
"""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

PINS = {
    2: (
        [2.004000287483648, 3.496047325490103, 2.002, 6.508999712516352, 5.0059526745098974, 3.4949999999999997],
        [
            0.022584782816729283,
            0.9766653075562058,
            0,
            0.23307253683016033,
            4.597772228646445,
            4.980349684765477,
            0.002618685608911849,
        ],
        0.1908770390797474,
    ),
    5: (
        [2.010005600832657, 3.490303121996194, 2.0049999999999994, 6.522494399167343, 5.014696878003806, 3.4875],
        [
            0.05376782452422738,
            1.0569447769647944,
            0,
            0.2774709564268543,
            4.585772228646446,
            4.988400317581881,
            0.005771028933296085,
        ],
        0.2240046481014454,
    ),
}


def coupled_frame():
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(16.0)
    atoms = molpy.Block()
    x = [(2, 2, 2), (2, 4, 2), (6, 5, 3), (8, 5, 5), (11, 9, 8)]
    v = [(0.2, -0.2, 0.1)] * 2 + [(0.45, 0.3, -0.25)] * 2 + [(0, 0, 0)]
    for key, column in zip(("x", "y", "z", "vx", "vy", "vz"), np.column_stack((x, v)).T, strict=True):
        atoms.insert(key, column.copy())
    atoms.insert("tag", np.arange(1, 6, dtype=np.int32))
    atoms.insert("type_id", np.array([1, 2, 2, 1, 1], dtype=np.uint64))
    atoms.insert("mass", np.array([1.0, 3.0, 3.0, 1.0, 1.0]))
    atoms.insert("group_mask", np.array([3, 3, 5, 5, 1], dtype=np.uint64))
    frame["atoms"] = atoms
    return frame


def test_run_coupled_loads():
    frame = coupled_frame()
    sim = atv.md.MD(units="lj", device="cpu")
    sim.set_integrator(atv.md.integrator.VelocityVerlet(0.01))
    pull = atv.md.FixSMD(K=2.5, velocity=-0.4, group_mask=2, couple_mask=4, direction=("auto", 1, None), r0=0.125)
    sim.set_evaluator(pull)
    step = 0
    for count in (2, 3):
        sim.run(frame, count)
        step += count
        centers, fix, energy = PINS[step]
        np.testing.assert_allclose([*pull.com, *pull.com2], centers, rtol=1e-8, atol=1e-10)
        vector = [*pull.force, pull.projected_force, pull.next_target, pull.distance, pull.accumulated_work]
        np.testing.assert_allclose(vector, fix, rtol=1e-8, atol=1e-10)
        assert pull.current_target == pytest.approx(fix[4] + 0.4 * 0.01, rel=1e-8)
        assert pull.last_energy == pytest.approx(energy, rel=1e-8)
        assert frame.meta["energy"] == pytest.approx(energy, rel=1e-8)
        forces = np.column_stack([frame["atoms"]["f" + j] for j in "xyz"])
        expected = np.outer([0.25, 0.75, -0.75, -0.25, 0], fix[:3])
        nonzero = expected != 0
        np.testing.assert_allclose(forces[nonzero], expected[nonzero], rtol=1e-8, atol=0)
        np.testing.assert_allclose(forces[~nonzero], 0, rtol=0, atol=1e-10)


@pytest.mark.parametrize("axis", [True, "AUTO", float("nan"), None])
def test_constructor_rejects_invalid_direction(axis):
    with pytest.raises(ValueError, match="FixSMD"):
        atv.md.FixSMD(2, 1, group_mask=2, couple_mask=4, direction=(axis, None, None))


def test_run_keeps_unwrapped_separation_across_face():
    frame = coupled_frame()
    atoms = frame["atoms"]
    atoms["x"][:] = [1, 1, 15.99, 15.99, 11]
    atoms["vx"][:] = [0, 0, 2, 2, 0]
    for axis in "xyz":
        atoms.insert("i" + axis, np.zeros(5, dtype=np.int32))
    frame["atoms"] = atoms
    sim = atv.md.MD(units="lj", device="cpu")
    sim.set_integrator(atv.md.integrator.VelocityVerlet(0.01))
    sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.01))
    pull = atv.md.FixSMD(2, 0, group_mask=2, couple_mask=4, direction=("auto", None, None))
    sim.set_evaluator(pull)
    sim.run(frame, 1)
    # Zero setup force. Both B atoms drift 0.02 across the face, hence K*0.02.
    assert pull.com2[0] == pytest.approx(16.01, rel=1e-12)
    assert pull.current_target == pytest.approx(14.99, rel=1e-12)
    assert pull.force[0] == pytest.approx(0.04, rel=1e-8)
    assert pull.last_energy == pytest.approx(0.0004, rel=1e-8)
    np.testing.assert_array_equal(frame["atoms"]["ix"], [0, 0, 1, 1, 0])
