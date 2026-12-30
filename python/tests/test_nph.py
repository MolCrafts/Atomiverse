"""Python binding checks for isotropic NoseHooverNH without a particle thermostat."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")


def _pair(reference, *, bath=False, cold=False, replace_npt=False):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(8.0)
    atoms = molpy.Block()
    for key, coord, velocity in zip("xyz", (4.14, 3.32, 3.25), (0.6, -0.4, 0.3), strict=True):
        atoms.insert(key, np.array([coord, 3.0]))
        atoms.insert("v" + key, np.zeros(2) if cold else np.array([-velocity, velocity]))
    atoms.insert("tag", np.array([2, 1], dtype=np.int32))
    atoms.insert("type_id", np.ones(2, dtype=np.uint32))
    atoms.insert("mass", np.ones(2))
    frame["atoms"] = atoms
    md = atv.md.MD(device="cpu", units="lj")
    md.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    md.set_evaluator(atv.potentials.pair.LJCut(1.0, 1.0, 2.5))
    if replace_npt:
        md.set_integrator(atv.md.integrator.NoseHooverNH(reference, 0.1, 0.002, 0.5, 0.002, mpchain=3))
    md.set_integrator(atv.md.integrator.NoseHooverNH(reference, 0, 0.002, 0.5, 0.002, mpchain=3))
    if bath:
        md.set_thermostat(atv.md.thermostat.Berendsen(0.8, 0.04, 0.002))
    return md, frame


def test_set_integrator_replaces_npt_pressure_order_before_berendsen():
    direct, first = _pair(0.9, bath=True)
    replaced, second = _pair(0.9, bath=True, replace_npt=True)
    # The first pressure kick after the bath affects the next step's volume.
    for step in (1, 2):
        direct.run(first, 1)
        replaced.run(second, 1)
        assert second.meta["thermostat_energy"] == first.meta["thermostat_energy"]
        assert second.box.volume() == first.box.volume()
        assert second.meta["conserved"] == first.meta["conserved"]
        if step == 1:
            # LAMMPS 2025.7.22.4.0, first step of MD.RunMatchesNphTrajectoryByTagAcrossChunks
            # (LJ, pchain 3, ptemp 0.9, temp/berendsen). Check the work returned to the Frame.
            assert replaced.barostat_reference_temperature == 0.9
            assert second.meta["thermostat_energy"] == pytest.approx(-0.029260420214703133, rel=1e-8, abs=1e-10)


def test_nph_reference_requires_setup_and_warm_start_or_explicit_temperature():
    cold, frame = _pair(0, cold=True)
    with pytest.raises(RuntimeError, match="NoseHooverNH"):
        _ = cold.barostat_reference_temperature
    with pytest.raises(RuntimeError, match="too close to zero"):
        cold.run(frame, 0)
    explicit, frame = _pair(0.9, cold=True)
    explicit.run(frame, 0)
    assert explicit.barostat_reference_temperature == 0.9
    assert frame.meta["kinetic"] == pytest.approx(0, abs=1e-10)
    with pytest.raises(AttributeError):
        explicit.barostat_reference_temperature = 1.0


def test_nph_velocity_edit_refreshes_the_first_kick():
    # Re-enter setup before any pressure kick. With the same mass reference
    # the edited trajectory and a fresh driver must have identical impulses.
    md, frame = _pair(0)
    md.run(frame, 0)
    reference = md.barostat_reference_temperature
    fresh, other = _pair(reference)
    for state in (frame, other):
        state["atoms"].insert("vx", np.array([-0.9, 0.9]))
    md.run(frame, 1)
    fresh.run(other, 1)
    assert md.barostat_reference_temperature == pytest.approx(2 * 0.61 / 3, rel=1e-12)
    assert frame.box.volume() == pytest.approx(other.box.volume(), rel=1e-12)
