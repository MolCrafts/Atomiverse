"""MD.run against LAMMPS 22 Jul 2025 Update 4 (wheel 2025.7.22.4.0).

Periodic LJ pair as below, mass 1, lj/cut 2.5 shifted, no tail, skin 0.3,
delay 0 every 1 check yes, dt=0.002. fix p all nph iso 0.002 0.002 0.5
mtk yes fixedpoint 0 0 0. Axes of nph.npy are pchain (3,0), ptemp
(omitted,0.9), bath (absent,fix bath all temp/berendsen 0.8 0.8 0.04),
and step (0,1,3,8). Each record has T0, unnormalized thermo temp press vol
pe ke etotal enthalpy, f_bath (zero without the bath), and gather_atoms
x,v,f in tag order. Both run 0+1+2+5 and 0+8 used pre no after setup.
"""

from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")
PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/nph.npy")


def _pair(reference, chain, bath, *, cold=False, replace_npt=False):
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
        md.set_integrator(atv.md.integrator.NoseHooverNH(reference, 0.1, 0.002, 0.5, 0.002, mpchain=chain))
    md.set_integrator(atv.md.integrator.NoseHooverNH(reference, 0, 0.002, 0.5, 0.002, mpchain=chain))
    if bath:
        md.set_thermostat(atv.md.thermostat.Berendsen(0.8, 0.04, 0.002))
    return md, frame


@pytest.mark.parametrize("chain", [3, 0])
@pytest.mark.parametrize("reference", [0.0, 0.9])
@pytest.mark.parametrize("bath", [False, True])
@pytest.mark.parametrize("chunks", [(0, 1, 2, 5), (0, 8)])
def test_nph_run_by_tag(chain, reference, bath, chunks):
    md, frame = _pair(reference, chain, bath)
    pins = PINS[int(chain == 0), int(reference > 0), int(bath)]
    step = 0
    for count in chunks:
        md.run(frame, count)
        step += count
        row = pins[(0, 1, 3, 8).index(step)]
        atoms = frame["atoms"]
        order = np.argsort(atoms["tag"])
        np.testing.assert_array_equal(np.asarray(atoms["tag"])[order], [1, 2])
        x, v, f = (np.column_stack([atoms[p + k] for k in "xyz"])[order] for p in ("", "v", "f"))
        np.testing.assert_allclose(x.ravel(), row[9:15], rtol=1e-8, atol=0)
        np.testing.assert_allclose(v.ravel(), row[15:21], rtol=0, atol=1e-8)
        np.testing.assert_allclose(f.ravel(), row[21:], rtol=1e-8, atol=0)
        meta = frame.meta
        kinetic = 0.5 * np.sum(v**2)
        assert meta["kinetic"] == pytest.approx(kinetic, rel=1e-12)
        volume = frame.box.volume()
        pressure = (sum(meta["stress"][:3]) + sum(meta["stress_kinetic"][:3])) / (3 * volume)
        total = meta["energy"] + kinetic
        for actual, expected in zip(
            (md.barostat_reference_temperature, 2 * kinetic / 3, pressure, volume), row[:4], strict=True
        ):
            assert actual == pytest.approx(expected, rel=1e-8, abs=1e-8)
        np.testing.assert_allclose(
            [meta["energy"], kinetic, total, total + pressure * volume], row[4:8], rtol=1e-8, atol=0
        )
        if bath:
            assert meta["thermostat_energy"] == pytest.approx(row[8], rel=1e-8, abs=1e-10)


def test_set_integrator_replaces_npt_pressure_order_before_berendsen():
    direct, first = _pair(0.9, 3, True)
    replaced, second = _pair(0.9, 3, True, replace_npt=True)
    # The first pressure kick after the bath affects the next step's volume.
    for _ in range(2):
        direct.run(first, 1)
        replaced.run(second, 1)
        assert second.meta["thermostat_energy"] == first.meta["thermostat_energy"]
        assert second.box.volume() == first.box.volume()
        assert second.meta["conserved"] == first.meta["conserved"]


def test_nph_one_external_rescale():
    bare, first = _pair(0.9, 3, False)
    driven, second = _pair(0.9, 3, True)
    bare.run(first, 1)
    driven.run(second, 1)
    assert first.box.volume() == second.box.volume()
    pre = first.meta["kinetic"]
    scale = np.sqrt(1 + 0.05 * (1.2 / pre - 1))
    assert abs(scale - 1) > 0.01 and abs(scale - scale**2) > 0.01
    for key in "xyz":
        for prefix in ("", "f"):
            np.testing.assert_array_equal(first["atoms"][prefix + key], second["atoms"][prefix + key])
        np.testing.assert_allclose(
            second["atoms"]["v" + key], scale * np.asarray(first["atoms"]["v" + key]), rtol=1e-12, atol=0
        )
    post = second.meta["kinetic"]
    assert post == pytest.approx(scale**2 * pre, rel=1e-12)
    assert second.meta["thermostat_energy"] == pytest.approx(pre - post, rel=1e-12)
    assert second.meta["conserved"] == pytest.approx(first.meta["conserved"] + post - pre, rel=1e-12)


def test_nph_reference_requires_setup_and_warm_start_or_explicit_temperature():
    cold, frame = _pair(0, 3, False, cold=True)
    with pytest.raises(RuntimeError, match="NoseHooverNH"):
        _ = cold.barostat_reference_temperature
    with pytest.raises(RuntimeError, match="too close to zero"):
        cold.run(frame, 0)
    explicit, frame = _pair(0.9, 3, False, cold=True)
    explicit.run(frame, 0)
    assert explicit.barostat_reference_temperature == 0.9
    assert frame.meta["kinetic"] == pytest.approx(0, abs=1e-10)
    with pytest.raises(AttributeError):
        explicit.barostat_reference_temperature = 1.0


def test_nph_velocity_edit_refreshes_the_first_kick():
    # Re-enter setup before any pressure kick. With the same mass reference
    # the edited trajectory and a fresh driver must have identical impulses.
    md, frame = _pair(0, 3, False)
    md.run(frame, 0)
    reference = md.barostat_reference_temperature
    fresh, other = _pair(reference, 3, False)
    for state in (frame, other):
        state["atoms"].insert("vx", np.array([-0.9, 0.9]))
    md.run(frame, 1)
    fresh.run(other, 1)
    assert md.barostat_reference_temperature == pytest.approx(2 * 0.61 / 3, rel=1e-12)
    assert frame.box.volume() == pytest.approx(other.box.volume(), rel=1e-12)
