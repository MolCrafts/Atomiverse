"""Periodic weighted torsions with independently sampled energy and torque."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv


@pytest.mark.parametrize(
    "explicit, spline, energy, fx, xx",
    [
        (True, False, 1.1586620141737445, 0.05858204356777603, 0.06463499886161093),
        (False, True, 1.1593179523200337, 0.05938012087568379, 0.0655155370392936),
    ],
    ids=["linear-torque", "spline-energy"],
)
def test_run_periodic_torsion(explicit, spline, energy, fx, xx):
    # LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, periodic cube 12,
    # pair_style zero 4.5, dihedral_style table/cut linear or spline, 128 bins,
    # dihedral_coeff 1 aat 0.73 95 160, N 32 RADIANS as below, explicit or NOF.
    # Bends of 78 and 88 degrees, phi = 0.63 rad. run 0: pe = edihed (norm no), fx of the
    # first atom, compute pressure NULL dihedral xx * volume.
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(12.0)
    frame.meta["units_style"] = "lj"
    xyz = np.array(
        [
            [1.1231330464764693, 11.240248451829085, 0.4124668223570116],
            [0.18, 11.73, 0.22],
            [0.5314285714285714, 0.257142857142858, 1.2742857142857142],
            [1.7652929794672303, 0.20083501220067923, 0.8378134366169281],
        ]
    )
    atoms = molpy.Block()
    for key, values in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, values.copy())
    atoms.insert("mass", np.ones(4))
    atoms.insert("type_id", np.ones(4, dtype=np.uint64))
    frame["atoms"] = atoms
    torsions = molpy.Block()
    for i, key in enumerate("ijkl"):
        torsions.insert("atom" + key, np.array([i], dtype=np.uint64))
    torsions.insert("type_id", np.zeros(1, dtype=np.uint64))
    frame["dihedrals"] = torsions
    x = 2 * np.pi * np.arange(32) / 32
    u = 1.7 + 0.43 * np.cos(x) + 0.29 * np.sin(x) - 0.14 * np.cos(2 * x)
    torque = 0.43 * np.sin(x) - 0.29 * np.cos(x) - 0.28 * np.sin(2 * x)
    driver = atv.Evaluate(units="lj")
    driver.set_evaluator(
        atv.potentials.dihedral.TableCut(
            [x],
            [u],
            [torque if explicit else []],
            128,
            K=[0.73],
            theta_lo=[np.deg2rad(95)],
            theta_hi=[np.deg2rad(160)],
            spline=spline,
        )
    )
    driver.run(frame)
    for key in ("energy", "energy_dihedral"):
        assert frame.meta[key] == pytest.approx(energy, rel=1e-8, abs=0)
    assert frame["atoms"]["fx"][0] == pytest.approx(fx, rel=1e-8, abs=0)
    assert frame.meta["stress"][0] == pytest.approx(xx, rel=1e-8, abs=0)


@pytest.mark.parametrize("name", ["K", "theta_lo", "theta_hi"])
def test_taper_properties_are_read_only(name):
    parameters = {"K": [0.73], "theta_lo": [1.2], "theta_hi": [2.6]}
    term = atv.potentials.dihedral.TableCut([[0, 1]], [[2, 1]], [[]], 4, **parameters)
    values = getattr(term, name)
    assert values == parameters[name]
    values[0] = 0.0
    with pytest.raises(AttributeError):
        setattr(term, name, values)
    assert getattr(term, name) == parameters[name]


def test_shared_reversed_tuples(bonded_frame):
    # At pi/2 both weights are on their plateaus. Reversing the four
    # indices preserves phi, so the constant tables add 3*(.5)^2 + 2*2^2.
    pairs = molpy.Block()
    for i, key in enumerate("ijkl"):
        pairs.insert("atom" + key, np.array([i, 3 - i], dtype=np.uint64))
    pairs.insert("type_id", np.array([0, 1], dtype=np.uint64))
    bonded_frame["dihedrals"] = pairs
    driver = atv.Evaluate(units="lj")
    driver.set_evaluator(
        atv.potentials.dihedral.TableCut([[0, 1]] * 2, [[3, 3], [2, 2]], [[], []], 4, [0.5, 2], [1.7, 1.9], [3, 3])
    )
    driver.run(bonded_frame)
    assert bonded_frame.meta["energy_dihedral"] == 8.75
    for key in "xyz":
        np.testing.assert_array_equal(bonded_frame["atoms"]["f" + key], 0)
    np.testing.assert_array_equal(bonded_frame.meta["stress"], 0)
