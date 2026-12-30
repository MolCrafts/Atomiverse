"""Periodic nanotube bends, including the discontinuous moment at the critical angle."""

from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), metal, atom_style angle, periodic
# 128 x 144 x 160 Å, mass 3000, pair_style zero 40, angle_style mesocnt.
# angle_coeff t buckling|harmonic C n m L or custom H [B beta_deg] as below,
# create_bonds single/angle t t t+1 t+2 special no (one-based), thermo_modify
# norm no, run 0. Wrapped xyz by ID, pe, eangle, gather_atoms("f") by ID,
# compute pressure NULL angle (xx yy zz xy xz yz) times volume / 1.6021765e6.
# Coordinates and forces are each zero-padded to four sites.
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/angle_nanotube_bend.npy")
_Bend = atv.potentials.angle.NanotubeBend
_A = (10, 10, 14.0, _Bend.Mode.buckling)
_B = (13, 4, 18.0, _Bend.Mode.buckling)
_CASES = [
    # Per chirality: half the threshold, threshold ± 1e-6, 0.29, 0.0005, harmonic 0.29 rad.
    *([[_A]] * 5),
    [(*_A[:3], _Bend.Mode.harmonic)],
    *([[_B]] * 5),
    [(*_B[:3], _Bend.Mode.harmonic)],
    *([(4.0, 1.25, np.deg2rad(t))] for t in (90.0001, 90, 89.9999)),
    [_A],  # straight
    [_A, _B],  # two adjacent angles sharing a leg
    [4.0],
]


def _frame(index, repeat=1):
    n = len(_CASES[index]) + 2
    frame = molpy.Frame()
    frame.box = molpy.Box.ortho([128.0, 144.0, 160.0])
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    for key, values in zip("xyz", _PINS[index, : 3 * n].reshape(n, 3).T, strict=True):
        atoms.insert(key, values.copy())
    atoms.insert("type_id", np.zeros(n, dtype=np.uint64))
    atoms.insert("mass", np.full(n, 3000.0))
    frame["atoms"] = atoms
    types = np.tile(np.arange(n - 2, dtype=np.uint64), repeat)
    angles = molpy.Block()
    for offset, key in enumerate(("atomi", "atomj", "atomk")):
        angles.insert(key, types + offset)
    angles.insert("type_id", types)
    frame["angles"] = angles
    return frame


@pytest.mark.parametrize("index", range(len(_CASES)))
@pytest.mark.parametrize("md,repeat", [(False, 1), pytest.param(True, 1, marks=needs("ATV_BUILD_MD")), (False, 17)])
def test_bending_matches_pin(index, md, repeat):
    frame = _frame(index, repeat)
    driver = (atv.md.MD if md else atv.Evaluate)(device="cpu", units="metal")
    driver.set_evaluator(_Bend(_CASES[index]))
    if md:
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        driver.set_thermo(1, keywords=["pe", "press"])
        driver.run(frame, 0)
    else:
        driver.run(frame)
    forces = np.column_stack([frame["atoms"]["f" + key] for key in "xyz"]).ravel()
    actual = np.r_[frame.meta["energy"], frame.meta["energy_angle"], forces, frame.meta["stress"]]
    expected = repeat * np.r_[_PINS[index, 12 : 14 + forces.size], _PINS[index, -6:]]
    np.testing.assert_array_equal(actual[expected == 0], 0.0)
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0.0)


def test_rows_are_read_only():
    rows = [_A, 4.0, (4.0, 1.25, 1.0)]
    bend = _Bend(rows)
    assert bend.rows == rows
    with pytest.raises(AttributeError):
        bend.rows = rows


def test_unknown_type():
    with pytest.raises(RuntimeError, match="angle type 1"):
        atv.Evaluate(device="cpu", units="metal").set_evaluator(_Bend([_A])).run(_frame(16))


def test_zero_leg():
    frame = _frame(15)
    frame["atoms"].insert("x", np.array([126.0, 126.0, 16.0]))
    with pytest.raises(RuntimeError, match="zero-length"):
        atv.Evaluate(device="cpu", units="metal").set_evaluator(_Bend([_A])).run(frame)
