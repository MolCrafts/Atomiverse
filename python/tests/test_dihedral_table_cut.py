"""Periodic weighted torsions with independently sampled energy and torque."""

from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, periodic cube 12,
# pair_style zero 4.5, dihedral_style table/cut linear then spline, 128 bins,
# dihedral_coeff 1 aat 0.73 95 160, N 32 RADIANS as below, explicit then NOF.
# Seven (alpha°, beta°, phi rad) cases per block: (78,88,.63), (123,84,-.71),
# (82,137,.92), (119,143,-1.37), (119,143,±.004) negative first, (168,118,1.11).
# Columns: wrapped input xyz, run 0 pe and edihed (norm no), gather_atoms f
# in ID order, then compute pressure NULL dihedral * volume (xx yy zz xy xz yz).
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/dihedral_table_cut.npy")


@pytest.mark.parametrize("md", [False, pytest.param(True, marks=needs("ATV_BUILD_MD"))])
@pytest.mark.parametrize("row", range(32))
def test_run_periodic_torsion(row, md):
    # The same four settings on an exact square (90, 90, 0) give
    # pe = edihed = 1.0604709999999997 and all 18 force and virial entries zero.
    if row < 28:
        pin = _PINS[row]
        mode = row // 7
    else:
        pin = np.r_[3, 4, 4, 4, 4, 4, 4, 5, 4, 3, 5, 4, [1.0604709999999997] * 2, np.zeros(18)]
        mode = row - 28
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(12.0)
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for key, values in zip("xyz", pin[:12].reshape(4, 3).T, strict=True):
        atoms.insert(key, values.copy())
    atoms.insert("tag", np.arange(1, 5, dtype=np.int32))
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
    driver = (atv.md.MD if md else atv.Evaluate)(units="lj")
    driver.set_evaluator(
        atv.potentials.dihedral.TableCut(
            [x],
            [u],
            [[] if mode % 2 else torque],
            128,
            K=[0.73],
            theta_lo=[np.deg2rad(95)],
            theta_hi=[np.deg2rad(160)],
            spline=mode >= 2,
        )
    )
    if md:
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        driver.set_thermo(1, keywords=["pe", "press"])
    for _ in range(2):
        if md:
            driver.run(frame, 0)
        else:
            driver.run(frame)
        forces = np.column_stack([frame["atoms"]["f" + key] for key in "xyz"])
        forces = forces[np.argsort(frame["atoms"]["tag"])]
        actual = np.r_[frame.meta["energy"], frame.meta["energy_dihedral"], forces.ravel(), frame.meta["stress"]]
        np.testing.assert_allclose(actual, pin[12:], rtol=1e-8, atol=0)
        np.testing.assert_allclose(forces.sum(axis=0), 0, atol=1e-12)
        assert abs(sum(frame.meta["stress"][:3])) < 1e-12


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
