"""Viscous drag through public Verlet calls."""

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

from atomiverse.md import MD, FixViscous


def test_constructor():
    drag = FixViscous(gamma=0.4, scales={2: 1.5})
    assert drag.device == "cpu"
    with pytest.raises(AttributeError):
        drag.device = "cuda"
    with pytest.raises(ValueError, match="positive type IDs"):
        FixViscous(0.4, scales={0: 1})


@pytest.mark.parametrize("missing", ["vx", "vy", "vz", "type_id"])
def test_run_requires_explicit_columns(argon_frame, n_atoms, missing):
    atoms = argon_frame["atoms"]
    for key in ("vx", "vy", "vz"):
        atoms.insert(key, np.zeros(n_atoms))
    del atoms[missing]
    argon_frame["atoms"] = atoms
    sim = MD(dt=0.01, units="lj")
    sim.set_evaluator(FixViscous(1))
    with pytest.raises((ValueError, RuntimeError), match=missing):
        sim.run(argon_frame, 0)


def test_run_retains_half_step_force_until_velocity_edit(argon_frame, n_atoms):
    atoms = argon_frame["atoms"]
    for axis in "xyz":
        atoms.insert("v" + axis, np.ones(n_atoms))
    argon_frame["atoms"] = atoms
    sim = MD(dt=0.1, units="lj")
    sim.set_evaluator(FixViscous(39.948, scales={1: 2}))
    sim.run(argon_frame, 0)
    np.testing.assert_allclose(argon_frame["atoms"]["fx"], -79.896)
    sim.run(argon_frame, 1)
    np.testing.assert_allclose(argon_frame["atoms"]["vx"], 0.81)
    sim.run(argon_frame, 1)
    np.testing.assert_allclose(argon_frame["atoms"]["fx"], -79.896 * 0.72)
    atoms = argon_frame["atoms"]
    atoms["vx"][0] = -2
    argon_frame["atoms"] = atoms
    sim.run(argon_frame, 0)
    assert argon_frame["atoms"]["fx"][0] == pytest.approx(159.792)
