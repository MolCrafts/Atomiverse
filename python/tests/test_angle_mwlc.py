"""Two-state bending with periodic legs, mixed types and shared atoms."""

from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, periodic 12-cube,
# atom_style angle, pair_style zero 3.5, angle_style mwlc. Angle type i spans
# atom IDs i,i+1,i+2 (one-based) with angle_coeff i K1 K2 mu temperature.
# Run 0, thermo_modify norm no. pe, eangle, compute pressure
# NULL angle times volume (xx yy zz xy xz yz), then gather_atoms("f") by ID.
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/angle_mwlc.npy")[0]
_A = (5.0, 0.8, 4.2, 1.0)
_B = (2.7, 1.3, 0.6, 1.7)
_XYZ = [(11.15, 0.35, 11.80), (0.35, 11.55, 0.45), (1.40, 11.13, 1.81), (1.85, 0.48, 1.53)]


def test_evaluate_bending():
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(12.0)
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    for key, values in zip("xyz", np.array(_XYZ).T, strict=True):
        atoms.insert(key, values.copy())
    atoms.insert("type_id", np.zeros(4, dtype=np.uint64))
    atoms.insert("mass", np.ones(4))
    frame["atoms"] = atoms
    types = np.arange(2, dtype=np.uint64)
    angles = molpy.Block()
    for offset, key in enumerate(("atomi", "atomj", "atomk")):
        angles.insert(key, types + offset)
    angles.insert("type_id", types)
    frame["angles"] = angles

    k1, k2, mu, temperature = np.array([_A, _B]).T
    # Match kB T in eV to the reduced oracle using the exact SI definitions.
    temperature = temperature * (1.602176634e-19 / 1.380649e-23)
    bend = atv.potentials.angle.WormLikeChain(K1=k1, K2=k2, mu=mu, temperature=temperature)
    driver = atv.Evaluate(device="cpu", units="metal")
    driver.set_evaluator(bend).run(frame)
    forces = np.column_stack([frame["atoms"]["f" + key] for key in "xyz"])
    actual = np.r_[frame.meta["energy"], frame.meta["energy_angle"], frame.meta["stress"], forces.ravel()]
    np.testing.assert_allclose(actual, _PINS, rtol=1e-8, atol=0)


def test_coefficients_are_read_only():
    bend = atv.potentials.angle.WormLikeChain(*zip(_A, _B, strict=True))
    for name, values in zip(("K1", "K2", "mu", "temperature"), zip(_A, _B, strict=True), strict=True):
        assert getattr(bend, name) == list(values)
        with pytest.raises(AttributeError):
            setattr(bend, name, [0.0, 0.0])
