"""Local registration and per-type CHARMM angle parameters."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp
from atomiverse.driver import Evaluate
from atomiverse.potentials.angle import Charmm, Harmonic

needs_cuda = pytest.mark.skipif(
    not hasattr(_cpp, "_CudaMD"), reason="needs ATV_BUILD_CUDA"
)


def test_constructor_checks_table_lengths():
    assert atv.potentials.angle.Charmm is Charmm
    with pytest.raises(ValueError, match="equal length"):
        Charmm([1], [2], [3, 4], [5])


@pytest.mark.parametrize(
    "device,use_md",
    [
        ("cpu", False),
        pytest.param("cuda", False, marks=needs_cuda),
        pytest.param("cuda", True, marks=needs_cuda),
    ],
)
def test_evaluate_endpoint_spring(device, use_md):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(20.0)
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    atoms.insert("x", np.array([3.0, 0.0, 0.0]))
    atoms.insert("y", np.array([0.0, 0.0, 4.0]))
    atoms.insert("z", np.zeros(3))
    atoms.insert("type_id", np.ones(3, dtype=np.uint64))
    atoms.insert("mass", np.ones(3))
    frame["atoms"] = atoms
    angles = molpy.Block()
    for i, key in enumerate(("atomi", "atomj", "atomk")):
        angles.insert(key, np.array([i], dtype=np.uint64))
    angles.insert("type_id", np.array([0], dtype=np.uint64))
    frame["angles"] = angles
    if use_md:
        from atomiverse.md import MD
        from atomiverse.md.integrator import VelocityVerlet

        driver = MD(device=device, units="metal")
        driver.set_integrator(VelocityVerlet(0.001))
    else:
        driver = Evaluate(device=device, units="metal")
    driver.set_evaluator(Charmm([2], [np.pi / 2], [2.5], [4]))
    if use_md:
        driver.run(frame, 0)
    else:
        driver.run(frame)
    assert frame.meta["energy"] == pytest.approx(2.5)
    np.testing.assert_allclose(frame["atoms"]["fx"], [-3, 0, 3])


@needs_cuda
def test_md_rejects_second_angle_style():
    from atomiverse.md import MD

    driver = MD(device="cuda", units="metal")
    driver.set_evaluator(Charmm([2], [1], [3], [1]))
    with pytest.raises(ValueError, match="set_angle already configured"):
        driver.set_evaluator(Harmonic([1], [2]))
