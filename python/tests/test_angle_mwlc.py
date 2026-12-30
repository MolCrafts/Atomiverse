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
# Run 0, thermo_modify norm no. Each row holds pe, eangle, compute pressure
# NULL angle times volume (xx yy zz xy xz yz), then gather_atoms("f") by ID.
# Three-atom decks leave the last three columns unused.
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/angle_mwlc.npy")
_A = (5.0, 0.8, 4.2, 1.0)
_B = (2.7, 1.3, 0.6, 1.7)
_BASE = [(11.15, 0.35, 11.80), (0.35, 11.55, 0.45), (1.40, 11.13, 1.81), (1.85, 0.48, 1.53)]
_CASES = [
    pytest.param(0, _BASE, [_A, _B], id="mixed"),
    pytest.param(1, _BASE, [_B, _A], id="swapped"),
    pytest.param(2, _BASE, [_A, _A], id="same"),
    pytest.param(3, _BASE, [(8.0, 0.8, 4.2, 1.0)] * 2, id="K1"),
    pytest.param(4, _BASE, [(5.0, 2.0, 4.2, 1.0)] * 2, id="K2"),
    pytest.param(5, _BASE, [(5.0, 0.8, 1.1, 1.0)] * 2, id="mu"),
    pytest.param(6, _BASE, [(5.0, 0.8, 4.2, 2.0)] * 2, id="temperature"),
    pytest.param(7, [*_BASE[:2], (0.06, 10.35, 1.25)], [_A], id="other-bend"),
    pytest.param(8, [(11.0, 4.0, 3.0), (0.0, 4.0, 3.0), (1.0, 4.0, 3.0)], [_A], id="straight"),
]


@pytest.mark.parametrize("index,xyz,coeff", _CASES)
@pytest.mark.parametrize("units", ["lj", "metal"])
def test_evaluate_bending(index, xyz, coeff, units):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(12.0)
    frame.meta["units_style"] = units
    atoms = molpy.Block()
    for key, values in zip("xyz", np.array(xyz).T, strict=True):
        atoms.insert(key, values.copy())
    atoms.insert("type_id", np.zeros(len(xyz), dtype=np.uint64))
    atoms.insert("mass", np.ones(len(xyz)))
    frame["atoms"] = atoms
    types = np.arange(len(coeff), dtype=np.uint64)
    angles = molpy.Block()
    for offset, key in enumerate(("atomi", "atomj", "atomk")):
        angles.insert(key, types + offset)
    angles.insert("type_id", types)
    frame["angles"] = angles

    k1, k2, mu, temperature = np.array(coeff).T
    if units == "metal":
        # Match kB T in eV to the reduced oracle using the exact SI definitions.
        temperature = temperature * (1.602176634e-19 / 1.380649e-23)
    bend = atv.potentials.angle.WormLikeChain(K1=k1, K2=k2, mu=mu, temperature=temperature)
    driver = atv.Evaluate(device="cpu", units=units)
    driver.set_evaluator(bend).run(frame)
    forces = np.column_stack([frame["atoms"]["f" + key] for key in "xyz"])
    stress = frame.meta["stress"]
    actual = np.r_[frame.meta["energy"], frame.meta["energy_angle"], stress, forces.ravel()]
    expected = _PINS[index, : actual.size]
    nonzero = expected != 0
    np.testing.assert_allclose(actual[nonzero], expected[nonzero], rtol=1e-8, atol=0)
    np.testing.assert_allclose(actual[~nonzero], 0.0, atol=1e-12)
    np.testing.assert_allclose(forces.sum(axis=0), 0.0, atol=1e-12)
    assert abs(sum(stress[:3])) < 1e-12


def test_coefficients_are_read_only():
    bend = atv.potentials.angle.WormLikeChain(*zip(_A, _B, strict=True))
    for name, values in zip(("K1", "K2", "mu", "temperature"), zip(_A, _B, strict=True), strict=True):
        assert getattr(bend, name) == list(values)
        with pytest.raises(AttributeError):
            setattr(bend, name, [0.0, 0.0])
