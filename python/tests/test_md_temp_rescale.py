"""Whole-system velocity rescaling through MD.set_thermostat.

LAMMPS 2025-07-22, periodic 12-cube, units lj, unit mass and sigma, shifted
lj/cut 2.5, skin 0.3, timestep 0.002, fix nve then fix temp/rescale.
For each endpoint run N start 0 stop 6 with thermo_modify norm no.
Pins are thermo pe/ke/temp, extract_fix("bath",0,0) and gather_atoms by tag.
"""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")


def _system(params, *, interacting=False, rigid=False):
    x = [(2, 2, 2), (3.25, 2.25, 2.125), (2.25, 3.375, 2.5)] if interacting else [(2, 2, 2), (3, 2, 2), (8, 2, 2)]
    v = [(0, 1, 0), (0, 1, 0), (0, -2, 0)] if rigid else [(1, 1, 1), (-1, -1, -1), (0, 0, 0)]
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(12.0)
    atoms = molpy.Block()
    for key, column in zip(("x", "y", "z", "vx", "vy", "vz"), np.column_stack((x, v)).T, strict=True):
        atoms.insert(key, column.astype(float))
    atoms.insert("tag", np.arange(1, 4, dtype=np.int32))
    atoms.insert("type_id", np.ones(3, dtype=np.uint32))
    atoms.insert("mass", np.ones(3))
    frame["atoms"] = atoms
    md = atv.md.MD(device="cpu", units="lj")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.002))
    md.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    md.set_evaluator(atv.potentials.pair.LJCut(float(interacting), 1.0, 2.5))
    if rigid:
        bonds = molpy.Block()
        for k, i in [("atomi", 0), ("atomj", 1), ("type_id", 1)]:
            bonds.insert(k, np.array([i], dtype=np.uint32))
        frame["bonds"] = bonds
        fix = atv.md.FixRattle(0.002, tolerance=1e-12, max_iter=200)
        fix.constrain_bond(1, 1.0)
        md.set_observer(fix)
    md.set_thermostat(atv.md.thermostat.TempRescale(*params))
    return md, frame


def test_device_error_identifies_supported_driver(monkeypatch):
    md = atv.md.MD(units="lj")
    monkeypatch.setattr(md, "_device", "cuda")
    with pytest.raises(ValueError, match=r"TempRescale requires MD\(device='cpu'\)"):
        md.set_thermostat(atv.md.thermostat.TempRescale(1, 1, 1, 0, 1))


def test_parameters_are_read_only():
    bath = atv.md.thermostat.TempRescale(every=2, T_start=3, T_stop=0, window=0.05, fraction=0.5)
    assert (bath.every, bath.T_start, bath.T_stop, bath.window, bath.fraction) == (2, 3, 0, 0.05, 0.5)
    with pytest.raises(AttributeError):
        bath.fraction = 1
    with pytest.raises(ValueError, match="every"):
        atv.md.thermostat.TempRescale(0, 3, 0, 0.05, 0.5)


@pytest.mark.parametrize("window, ke, work", [(0.5, 3.0, 0.0), (0.500001, 3.0, 0.0), (0.499999, 3.75, -0.75)])
def test_window_includes_boundary(window, ke, work):
    # epsilon=0, fix bath all temp/rescale 2 1.5 1.5 <window> 0.5
    md, frame = _system((2, 1.5, 1.5, window, 0.5))
    md.run(frame, 1)
    assert frame.meta["thermostat_energy"] == 0.0
    md.run(frame, 1)
    assert frame.meta["kinetic"] == pytest.approx(ke, rel=1e-8)
    assert frame.meta["thermostat_energy"] == pytest.approx(work, rel=1e-8, abs=1e-10)


def test_rattle_ramp_uses_five_degrees_of_freedom():
    # epsilon=0, bond 1-2, fix r all rattle 1e-12 200 0 b 1, then bath as below.
    md, frame = _system((2, 3, 0, 0.05, 0.5), rigid=True)
    md.set_run_span(0, 6)
    for count, temp, work in [(0, 1.2, 0.0), (2, 1.6, -1.0), (1, 1.6, -1.0), (1, 1.3, -0.25), (2, 0.65, 1.375)]:
        md.run(frame, count)
        assert 2 * frame.meta["kinetic"] / 5 == pytest.approx(temp, rel=1e-8)
        assert frame.meta["thermostat_energy"] == pytest.approx(work, rel=1e-8, abs=1e-10)
        assert frame.meta["energy"] == pytest.approx(0, abs=1e-10)
        for axis in "xyz":
            np.testing.assert_allclose(frame["atoms"]["f" + axis], 0, atol=1e-10)


@pytest.mark.parametrize("chunks", [(6,), (0, 6), (0, 1, 2, 3)])
def test_shifted_lj_ramp_by_tag(chunks):
    # epsilon=1, fix bath all temp/rescale 2 3 0 0.05 0.5
    md, frame = _system((2, 3, 0, 0.05, 0.5), interacting=True)
    if len(chunks) > 2:
        md.set_run_span(0, 6)
    for count in chunks:
        md.run(frame, count)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(np.asarray(atoms["tag"])[order], [1, 2, 3])
    expected = {
        "": np.array(
            [
                [2.013520575719982, 2.013452664539052, 2.0133786977640495],
                [3.2364491940761924, 2.2366879615135025, 2.1116708129748023],
                [2.250030230203826, 3.374859373947446, 2.4999504892611486],
            ]
        ),
        "v": np.array(
            [
                [0.8077652142056881, 0.8000739869643598, 0.7916199012203824],
                [-0.8111302048011816, -0.7841009869712937, -0.7859980381969464],
                [0.00336499059549307, -0.01597299999306584, -0.005621863023436008],
            ]
        ),
        "f": np.array(
            [
                [2.5631290834793212, 1.657504734847881, 0.6279570280661594],
                [-2.943215372495061, 0.25591391454466617, 0.04477032928461891],
                [0.38008628901574015, -1.9134186493925471, -0.6727273573507784],
            ]
        ),
    }
    for prefix, reference in expected.items():
        got = np.column_stack([atoms[prefix + c] for c in "xyz"])[order]
        np.testing.assert_allclose(got, reference, rtol=1e-8, atol=0)
    assert frame.meta["energy"] == pytest.approx(-1.3581814076958239, rel=1e-8)
    assert frame.meta["kinetic"] == pytest.approx(1.9050513210499638, rel=1e-8)
    assert frame.meta["thermostat_energy"] == pytest.approx(1.1958138475352493, rel=1e-8)
    stress = expected["v"].T @ expected["v"]
    voigt = stress[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    np.testing.assert_allclose(frame.meta["stress_kinetic"], voigt, rtol=1e-8, atol=0)
