"""Fixed harmonic wall pins from LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0).

One unit mass initially at rest, units lj, box [0,16]^3, pair_style zero 2.5,
fix w all wall/harmonic <face> 8 1.25 1 4 units box, fix_modify w energy yes
virial yes. Read f_w, f_w[1], x, v, f and compute pressure NULL fix times volume.
"""

import gc

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")


@pytest.fixture
def particle():
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(16, pbc=[False, True, True])
    atoms = molpy.Block()
    atoms.insert("type_id", np.ones(1, dtype=np.uint32))
    for key, value in zip(("x", "y", "z", "vx", "vy", "vz", "mass"), (9.5, 8, 8, 0, 0, 0, 1), strict=True):
        atoms.insert(key, np.array([value], dtype=float))
    frame["atoms"] = atoms
    return frame


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize(
    "distance, energy, force, virial",
    [
        (1.5, 7.8125, 6.25, 9.375),
        (2, 5, 5, 10),
        (2.5, 2.8125, 3.75, 9.375),
        (3, 1.25, 2.5, 7.5),
        (4 - 2**-12, 7.450580596923828e-08, 0.0006103515625, 0.0024412572383880615),
        (4, 0, 0, 0),
        (4 + 2**-12, 0, 0, 0),
        (5, 0, 0, 0),
    ],
)
def test_evaluate_face(particle, axis, side, distance, energy, force, virial):
    particle.box = molpy.Box.cube(16, pbc=[k != axis for k in range(3)])
    for k, key in enumerate("xyz"):
        particle["atoms"].insert(key, np.array([8.0 - side * distance if k == axis else 8.0]))
    face = atv.md.FixWallHarmonic(axis=axis, side=side, wall_pos=8, epsilon=1.25, cutoff=4)
    point = atv.Evaluate(units="lj")
    point.set_evaluator(face)
    point.run(particle)
    assert particle.meta["energy"] == pytest.approx(energy, rel=1e-8, abs=0 if energy else 1e-10)
    assert face.last_reaction == pytest.approx(side * force, rel=1e-8, abs=1e-10)
    for k, key in enumerate(("fx", "fy", "fz")):
        expected = -side * force if k == axis else 0
        assert particle["atoms"][key][0] == pytest.approx(expected, rel=1e-8, abs=0 if expected else 1e-10)
    np.testing.assert_allclose(particle.meta["stress"], np.eye(6)[axis] * virial, rtol=1e-8, atol=1e-10)


def test_run_initial_kick(particle):
    # Same xlo deck, fix n all nve, timestep 0.001, run 3.
    driver = atv.md.MD(units="lj")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
    face = atv.md.FixWallHarmonic(0, -1, 8, 1.25, 4)
    driver.set_evaluator(face)
    driver.run(particle, 3)
    atoms = particle["atoms"]
    assert atoms["x"][0] == pytest.approx(9.500028124953124, rel=1e-8)
    assert atoms["vx"][0] == pytest.approx(0.01874992578132813, rel=1e-8)
    assert atoms["fx"][0] == pytest.approx(6.249929687617191, rel=1e-8)
    assert face.last_reaction == pytest.approx(-6.249929687617191, rel=1e-8)
    assert particle.meta["energy"] == pytest.approx(7.812324220031742, rel=1e-8)
    np.testing.assert_allclose(particle.meta["stress"], [9.375070310405277, 0, 0, 0, 0, 0], rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("driver_type", [atv.Evaluate, atv.md.MD])
def test_set_evaluator_keeps_faces_alive(particle, driver_type):
    driver = driver_type(units="lj")
    low = atv.md.FixWallHarmonic(0, -1, 8, 1.25, 4)
    high = atv.md.FixWallHarmonic(0, 1, 12.5, 1.25, 4)
    driver.set_evaluator(low)
    driver.set_evaluator(high)
    driver.set_evaluator(atv.md.FixWallHarmonic(1, -1, 6, 1.25, 4))
    gc.collect()
    if driver_type is atv.md.MD:
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
    for _ in range(2):
        if driver_type is atv.md.MD:
            driver.run(particle, 0)
        else:
            driver.run(particle)
        assert low.last_reaction == -6.25
        assert high.last_reaction == 2.5
        assert particle["atoms"]["fx"][0] == 3.75
        assert particle["atoms"]["fy"][0] == 5


def test_constructor_exposes_read_only_parameters():
    parameters = {"axis": 2, "side": -1, "wall_pos": 0.5, "epsilon": 1.25, "cutoff": 4.0}
    face = atv.md.FixWallHarmonic(**parameters)
    for name, value in parameters.items():
        assert getattr(face, name) == value
        with pytest.raises(AttributeError):
            setattr(face, name, value)


def test_constructor_validates_parameters_and_exposes_read_only_reaction():
    with pytest.raises(ValueError, match="positive finite"):
        atv.md.FixWallHarmonic(0, -1, 0, np.nan, 1)
    face = atv.md.FixWallHarmonic(0, -1, 0, 16, 1)
    assert face.device == "cpu"
    assert face.last_reaction == 0
    with pytest.raises(AttributeError):
        face.last_reaction = 1


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("distance", [0.0, -0.25])
def test_evaluate_rejects_contact_and_penetration(particle, side, distance):
    particle["atoms"].insert("x", np.array([8.0 - side * distance]))
    point = atv.Evaluate(units="lj")
    point.set_evaluator(atv.md.FixWallHarmonic(0, side, 8, 1.25, 4))
    with pytest.raises(RuntimeError, match=r"on or inside.*atom 0 on axis x, plane 8"):
        point.run(particle)


@pytest.mark.parametrize("driver_type", [atv.Evaluate, atv.md.MD])
def test_run_requires_wall_on_each_open_axis(particle, driver_type):
    particle.box = molpy.Box.cube(16, pbc=[False, False, True])
    driver = driver_type(units="lj")
    driver.set_evaluator(atv.md.FixWallHarmonic(0, -1, 8, 1.25, 4))
    if driver_type is atv.md.MD:
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
    steps = (0,) if driver_type is atv.md.MD else ()
    with pytest.raises(RuntimeError, match="requires periodicity"):
        driver.run(particle, *steps)
