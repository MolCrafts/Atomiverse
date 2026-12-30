"""LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, pair_style zero 2.5.

Periodic box and atoms below, nve dt 0.01, fix pull A smd cvel 2.5 v couple B
<axes> 0.125. Rows give compute com for A and B, extract_fix vector 1..7 and
unnormalized pe plus the frozen spring energy. Outside the guard U=|F|²/(2K).
For all-auto use K(|distance-R|-r0)²/2, including guarded setup. Continued
runs use pre no. Forces are the pinned A load times the signed mass fractions.
"""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

PINS = {
    ("2 -0.5 NULL", 0): (
        [2, 3.5, 2, 6.5, 5, 3.5],
        [
            6.005978497049053,
            4.804782797639242,
            0,
            4.661323995957018,
            2.0655528128088303,
            4.9749371855331,
            0.018645295983828074,
        ],
        11.831543087901117,
    ),
    ("2 -0.5 NULL", 2): (
        [2.004300211678718, 3.4962405942551147, 2.002, 6.508699788321282, 5.005759405744886, 3.4949999999999997],
        [
            5.998248739609868,
            4.8325908202106564,
            0,
            4.647080593614066,
            2.0735528128088303,
            4.979689908849667,
            0.055851591257581226,
        ],
        11.866584395563134,
    ),
    ("2 -0.5 NULL", 5): (
        [2.0118748421758936, 3.4915083712121913, 2.0049999999999994, 6.520625157824107, 5.013491628787809, 3.4875],
        [
            5.98103513401669,
            4.869776257892809,
            0,
            4.621362149876894,
            2.0855528128088303,
            4.9842821644845055,
            0.11141544405502583,
        ],
        11.897500415255706,
    ),
    ("auto auto auto", 0): ([2, 3.5, 2, 6.5, 5, 3.5], [0, 0, 0, 0, 4.9709371855331, 4.9749371855331, 0], 0.01953125),
    ("auto auto auto", 2): (
        [
            2.003993313013037,
            3.4959977648161296,
            2.001997777440091,
            6.509006686986963,
            5.006002235183871,
            3.4950022225599087,
        ],
        [
            -0.2522415827793381,
            -0.08454712250354178,
            -0.0835952688862788,
            -0.27885874737369065,
            4.962937185533101,
            4.980393686583625,
            -0.0022982626698832866,
        ],
        0.015552440197364605,
    ),
    ("auto auto auto", 5): (
        [
            2.009936945615376,
            3.489978868793904,
            2.004979099472795,
            6.522563054384625,
            5.015021131206097,
            3.4875209005272048,
        ],
        [
            -0.20624498531331872,
            -0.06970050507888649,
            -0.0677580647310137,
            -0.22800506509995605,
            4.950937185533102,
            4.988735159493119,
            -0.005238136096953108,
        ],
        0.010397261942247086,
    ),
    ("auto 1 NULL", 0): (
        [2, 3.5, 2, 6.5, 5, 3.5],
        [0, 0.9375000000000002, 0, 0.2033723042049902, 4.605772228646444, 4.9749371855331, 0.0008134892168199609],
        0.17578125000000008,
    ),
    ("auto 1 NULL", 2): (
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
    ("auto 1 NULL", 5): (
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


@pytest.mark.parametrize("chunks", [(0, 2, 3), (2, 3), (5,)])
@pytest.mark.parametrize(
    "axes,direction,v",
    [
        ("2 -0.5 NULL", (2, -0.5, None), 0.4),
        ("auto auto auto", ("auto",) * 3, -0.4),
        ("auto 1 NULL", ("auto", 1, None), -0.4),
    ],
)
def test_run_coupled_loads(chunks, axes, direction, v):
    frame = coupled_frame()
    sim = atv.md.MD(units="lj", device="cpu")
    sim.set_integrator(atv.md.integrator.VelocityVerlet(0.01))
    pull = atv.md.FixSMD(K=2.5, velocity=v, group_mask=2, couple_mask=4, direction=direction, r0=0.125)
    sim.set_evaluator(pull)
    step = 0
    for count in chunks:
        sim.run(frame, count)
        step += count
        centers, fix, energy = PINS[axes, step]
        np.testing.assert_allclose([*pull.com, *pull.com2], centers, rtol=1e-8, atol=1e-10)
        vector = [*pull.force, pull.projected_force, pull.next_target, pull.distance, pull.accumulated_work]
        np.testing.assert_allclose(vector, fix, rtol=1e-8, atol=1e-10)
        assert pull.current_target == pytest.approx(fix[4] - v * 0.01, rel=1e-8)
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
