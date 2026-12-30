"""Gaussian mixture bends through Evaluate and their coefficient tables."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv


def test_run_periodic_mixture():
    # LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, periodic cube of side 12,
    # pair_style zero 3.5, angle_style gaussian, angle_coeff type T n (A w center_deg)...
    # on successive triples, thermo_modify norm no, run 0: pe, fx of the first atom
    # and volume * compute pressure NULL angle xx.
    xyz = np.array([(11.35, 0.35, 0.65), (0.35, 11.55, 0.45), (1.30, 11.94, 1.49), (1.75, 1.29, 1.21)])
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(12.0)
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for key, values in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, values.copy())
    atoms.insert("mass", np.ones(4))
    atoms.insert("type_id", np.ones(4, dtype=np.uint64))
    frame["atoms"] = atoms
    angles = molpy.Block()
    types = np.arange(2, dtype=np.uint64)
    for offset, key in enumerate(("atomi", "atomj", "atomk")):
        angles.insert(key, types + np.uint64(offset))
    angles.insert("type_id", types)
    frame["angles"] = angles

    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_evaluator(
        atv.potentials.angle.Gaussian(
            temperature=[1.2, 0.85],
            peaks=[
                [(0.43, 0.51, np.deg2rad(88)), (0.78, 0.74, np.deg2rad(119))],
                [(0.64, 0.64, np.deg2rad(95)), (0.51, 0.47, np.deg2rad(124))],
            ],
        )
    )
    driver.run(frame)
    assert frame.meta["energy"] == frame.meta["energy_angle"]
    assert frame.meta["energy_angle"] == pytest.approx(-0.07661259418440174, rel=1e-8, abs=0)
    assert frame["atoms"]["fx"][0] == pytest.approx(0.13688697297730135, rel=1e-8, abs=0)
    assert frame.meta["stress"][0] == pytest.approx(-0.126937435153291, rel=1e-8, abs=0)


def test_constructor_owns_read_only_tables():
    term = atv.potentials.angle.Gaussian([1.2], [[(0.5, 0.7, 1.9)]])
    assert term.temperature == [1.2]
    np.testing.assert_array_equal(term.peaks, [[[0.5, 0.7, 1.9]]])
    for name in ("temperature", "peaks"):
        values = getattr(term, name)
        values.clear()
        assert len(getattr(term, name)) == 1
        with pytest.raises(AttributeError):
            setattr(term, name, values)
