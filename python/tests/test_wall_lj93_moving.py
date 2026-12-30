"""LJ 9-3 compression pins from LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0).

units lj, boundary f p p, four unit masses at rest in the slab below,
pair_style zero 2.5, fix n all nve, timestep 0.002. fix w all wall/lj93
xlo v_lo 0.5 1 2.5 xhi v_hi 0.75 1 2.5 units box, fix_modify w energy yes
virial yes. Equal variables ramp(2,2.2) and ramp(10,9.8) or constants 2,10.
run 0,2,2 or 4 with start 0 stop 4. Unnormalized pe, f_w[1:2], gathered x,v,f.
"""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

INITIAL = (
    -0.8120879590555828,
    [0.839496952663183, -0.939714419843585],
    [2.95, 8.8, 4.5],
    [0, 0, 0],
    [-0.839496952663183, 0.939714419843585, 0],
)
MID = (
    -0.9716247551290793,
    [-0.12910835412814065, -1.1898108206611393],
    [2.949994380257719, 8.800008014791045, 4.4999998337801355],
    [-0.001796149226817966, 0.00425749192253784, -0.00012822653951432815],
    [0.17422496126198617, 1.1898108206611393, -0.04511660713384553],
)
FINAL = (
    -0.8764390399469921,
    [-5.8609522204325595, -1.3499999669215172],
    [2.94999559769235, 8.800034998371926, 4.499998944140438],
    [0.008145050931419831, 0.009394487663945234, -0.0003249338316245161],
    [5.914409350181284, 1.3499999669215172, -0.05345712974872455],
)
FIXED = (
    -0.8121387693458557,
    [0.839421856171783, -0.9397867611601244],
    [2.949973136472907, 8.800030071223134, 4.5],
    [-0.0067157691337451164, 0.007517914294690193, 0],
    [-0.839421856171783, 0.9397867611601244, 0],
)


def slab():
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(12, pbc=[False, True, True])
    atoms = molpy.Block()
    atoms.insert("type_id", np.ones(4, dtype=np.uint32))
    atoms.insert("mass", np.ones(4))
    for key, values in zip("xyz", ([2.95, 8.8, 4.5, 6], [3, 6, 9, 4], [3, 6, 9, 8]), strict=True):
        atoms.insert(key, np.array(values, dtype=float))
        atoms.insert("v" + key, np.zeros(4))
    frame["atoms"] = atoms
    return frame


def check_sample(frame, faces, pin):
    energy, reactions, x, vx, fx = pin
    assert frame.meta["energy"] == pytest.approx(energy, rel=1e-8, abs=0)
    np.testing.assert_allclose([face.last_reaction for face in faces], reactions, rtol=1e-8, atol=0)
    atoms = frame["atoms"]
    for key, expected in zip(("x", "y", "z", "vx"), ([*x, 6], [3, 6, 9, 4], [3, 6, 9, 8], [*vx, 0]), strict=True):
        np.testing.assert_allclose(atoms[key], expected, rtol=1e-8, atol=1e-10)
    for key in ("vy", "vz", "fy", "fz"):
        np.testing.assert_allclose(atoms[key], 0, atol=1e-10)
    for actual, expected in zip(atoms["fx"], [*fx, 0], strict=True):
        assert actual == pytest.approx(expected, rel=1e-8, abs=0 if expected else 1e-10)


@pytest.mark.parametrize("ramp", [None, (2.2, 1, 4)])
def test_ramp_is_read_only(ramp):
    face = atv.md.FixWallLJ93(0, -1, 2, 0.5, 1, 2.5, ramp=ramp)
    assert face.ramp == ramp
    with pytest.raises(AttributeError):
        face.ramp = (2.4, 2, 6)


def test_observer_lists_moving_wall():
    with pytest.raises(TypeError, match=r"FixWallLJ93 \(fixed or moving on CPU\)"):
        atv.md.MD(units="lj").set_observer(object())


@pytest.mark.parametrize("ends", [(2.2, 9.8), (2, 10), None])
def test_run_compression(ends):
    driver = atv.md.MD(units="lj")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(0.002))
    faces = [
        atv.md.FixWallLJ93(0, -1, 2, 0.5, 1, 2.5, ramp=(ends[0], 0, 4) if ends else None),
        atv.md.FixWallLJ93(0, 1, 10, 0.75, 1, 2.5, ramp=(ends[1], 0, 4) if ends else None),
    ]
    for face in faces:
        driver.set_evaluator(face)
    frame = slab()
    driver.run(frame, 0)
    check_sample(frame, faces, INITIAL)
    if ends == (2.2, 9.8):
        driver.run(frame, 2)
        check_sample(frame, faces, MID)
        driver.run(frame, 2)
        check_sample(frame, faces, FINAL)
        frame = slab()
        driver.run(frame, 0)
        check_sample(frame, faces, INITIAL)
    driver.run(frame, 4)
    check_sample(frame, faces, FINAL if ends == (2.2, 9.8) else FIXED)


def test_evaluate_uses_initial_plane_and_requires_confinement():
    frame = slab()
    faces = [
        atv.md.FixWallLJ93(0, -1, 2, 0.5, 1, 2.5, ramp=(2.2, 0, 4)),
        atv.md.FixWallLJ93(0, 1, 10, 0.75, 1, 2.5, ramp=(9.8, 0, 4)),
    ]
    point = atv.Evaluate(units="lj")
    for face in faces:
        point.set_evaluator(face)
    point.run(frame)
    check_sample(frame, faces, INITIAL)
    frame.box = molpy.Box.cube(12, pbc=[False, False, True])
    with pytest.raises(RuntimeError, match="requires periodicity"):
        point.run(frame)


def test_observer_borrows_moving_face():
    frame = slab()
    driver = atv.md.MD(units="lj")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(0.002))
    face = atv.md.FixWallLJ93(0, -1, 2, 0.5, 1, 2.5, ramp=(2.2, 0, 4))
    driver.set_observer(face)
    driver.run(frame, 2)
    assert face.last_reaction == pytest.approx(MID[1][0], rel=1e-8)


def test_constructor_rejects_invalid_schedule_and_unsupported_device():
    with pytest.raises(ValueError, match="first < last"):
        atv.md.FixWallLJ93(0, -1, 2, 0.5, 1, 2.5, ramp=(2.2, 4, 4))
    with pytest.raises(ValueError, match="cpu"):
        atv.md.FixWallLJ93(0, -1, 2, 0.5, 1, 2.5, ramp=(2.2, 0, 4), device="cuda")
