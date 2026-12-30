"""Signed exponential torsions through the public Frame interface."""

from math import radians
from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), periodic 12 x 13 x 14, units lj,
# pair_style zero 4, dihedral_style cosine/shift/exp, coefficients (2,37,a)
# and (0.7,-61,-1.75) in degrees. Mixed rows add the second tuple and a
# harmonic bond (2,0.5) between the two central atoms of the first tuple.
# run 0, thermo_modify norm no. Each row stores phi (degrees), a, mixed, planar,
# xyz (5x3), pe, edihed, volume * compute pressure NULL virial (xx yy zz xy xz yz),
# gather_atoms f (5x3). Unused fifth atoms are padded with zeros.
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/dihedral_cosine_shift_exp.npy")


def _evaluate(pin, driver_type):
    _, a, mixed, _ = pin[:4]
    n = 5 if mixed else 4
    xyz = pin[4:19].reshape(5, 3)[:n]
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.ortho([12, 13, 14])
    atoms = molpy.Block()
    for key, values in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, values.copy())
    atoms.insert("mass", np.ones(n))
    atoms.insert("tag", np.arange(7, 7 + 3 * n, 3, dtype=np.int32))
    frame["atoms"] = atoms
    torsions = molpy.Block()
    for i, axis in enumerate("ijkl"):
        torsions.insert("atom" + axis, np.arange(i, i + n - 3, dtype=np.uint32))
    torsions.insert("type_id", np.arange(n - 3, dtype=np.uint32))
    frame["dihedrals"] = torsions
    driver = driver_type(device="cpu", units="lj")
    if mixed:
        bonds = molpy.Block()
        for key, index in (("atomi", 1), ("atomj", 2), ("type_id", 0)):
            bonds.insert(key, np.array([index], dtype=np.uint32))
        frame["bonds"] = bonds
        driver.set_evaluator(atv.potentials.bond.Harmonic([2], [0.5]))
    driver.set_evaluator(
        atv.potentials.dihedral.CosineShiftExp(umin=[2, 0.7], phi0=[radians(37), radians(-61)], a=[a, -1.75])
    )
    if driver_type is atv.md.MD:
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        driver.run(frame, 0)
    else:
        driver.run(frame)
    forces = np.column_stack([np.asarray(frame["atoms"][k]) for k in ("fx", "fy", "fz")])
    forces = forces[np.argsort(frame["atoms"]["tag"])]
    return frame, forces


@pytest.mark.parametrize("pin", _PINS)
@pytest.mark.parametrize("driver_type", [atv.Evaluate, atv.md.MD])
def test_run_torsions(pin, driver_type):
    frame, forces = _evaluate(pin, driver_type)
    n = len(forces)
    np.testing.assert_allclose([frame.meta["energy"], frame.meta["energy_dihedral"]], pin[19:21], rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], pin[21:27], rtol=1e-8, atol=0)
    np.testing.assert_allclose(forces.ravel(), pin[27 : 27 + 3 * n], rtol=1e-8, atol=0)


@pytest.mark.parametrize("offset", [11, 23])
@pytest.mark.parametrize("a", [2.5, -1.75])
def test_run_restoring_torque(offset, a):
    energies = []
    torques = []
    for angle in (37 - offset, 37 + offset):
        (pin,) = _PINS[(_PINS[:, 0] == angle) & (_PINS[:, 1] == a) & (_PINS[:, 2] == 0)]
        frame, forces = _evaluate(pin, atv.Evaluate)
        energies.append(frame.meta["energy_dihedral"])
        # The central bond runs along (2,3,6)/7. The last bond stays in one image.
        xyz = pin[4:19].reshape(5, 3)
        torques.append(np.dot([2, 3, 6], np.cross(xyz[3] - xyz[2], forces[3])) / 7)
    assert torques[0] > 0
    np.testing.assert_allclose(energies[0], energies[1], rtol=1e-12, atol=0)
    np.testing.assert_allclose(torques[0], -torques[1], rtol=1e-12, atol=0)


def test_coefficients_are_read_only():
    term = atv.potentials.dihedral.CosineShiftExp([2], [0.7], [-1])
    for key, value in (("umin", 2), ("phi0", 0.7), ("a", -1)):
        getattr(term, key)[0] = 99
        assert getattr(term, key) == [value]
        with pytest.raises(AttributeError):
            setattr(term, key, [99])
