"""Bomont–Bretonnet energy, force and extensive pair virial through Evaluate."""

import gc
from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, periodic 12 x 13 x 14,
# born/gauss 5 with the rows below, thermo_modify norm no, run 0. Columns are
# pe, epair, gather_atoms f in tag order and compute pressure NULL pair times
# 12*13*14 (xx, yy, zz, xy, xz, yz). Row 2 is unshifted, row 7 uses pair_modify
# shift yes.
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/pair_born_gauss.npy")
_COEFFS = {
    (0, 0): (85, 1.8, 0.8, 3.4, 1.85),
    (1, 0): (100, 2, 1, 4, 2),
    (1, 1): (110, 2.15, 1.2, 3.6, 2.15),
}
_XYZ = [[0.3, 2.1, 3.1], [10.6, 2.7, 3.6], [1.25, 3.5, 4.35], [2.85, 2.92, 2.2], [11.4, 1.1, 5.2]]
_TYPES = [0, 1, 0, 1, 1]


def _evaluate(shift=False, typed=True):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.ortho([12.0, 13.0, 14.0])
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, len(_XYZ) + 1, dtype=np.int32))
    atoms.insert("mass", np.ones(len(_XYZ)))
    if typed:
        atoms.insert("type_id", np.array(_TYPES, dtype=np.uint64))
    for axis, values in zip("xyz", np.array(_XYZ).T, strict=True):
        atoms.insert(axis, values.copy())
    frame["atoms"] = atoms
    sim = atv.Evaluate(device="cpu", units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(5, 0.3))
    sim.set_evaluator(atv.potentials.pair.BornGauss(_COEFFS, 5, energy_shift=shift))
    gc.collect()
    sim.run(frame)
    atoms = frame["atoms"]
    forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])[np.argsort(atoms["tag"])]
    return np.r_[frame.meta["energy"], frame.meta["energy_pair"], forces.ravel(), frame.meta["stress"]]


@pytest.mark.parametrize("row, shift", [(2, False), (7, True)])
def test_evaluate_periodic_mixture(row, shift):
    np.testing.assert_allclose(_evaluate(shift), _PINS[row], rtol=1e-8, atol=0)


def test_uniform_coefficients_and_read_only_parameters():
    pair = atv.potentials.pair.BornGauss(100, 2, 1, 4, 2, 5)
    assert pair.cutoff == 5
    assert tuple(pair.coeffs) == (100, 2, 1, 4, 2)
    assert pair.energy_shift is False
    assert tuple(pair.special) == (1, 1, 1)
    with pytest.raises(AttributeError):
        pair.cutoff = 6
    with pytest.raises(AttributeError):
        pair.coeffs = (1, 1, 1, 1, 1)
    with pytest.raises(AttributeError):
        pair.special = (0, 0, 0)
    with pytest.raises(AttributeError):
        pair.energy_shift = True
    with pytest.raises(TypeError):
        atv.potentials.pair.BornGauss({(0, 0): (1, 2, 3, 4)}, 5)


def test_typed_coefficients_are_an_unordered_pair_snapshot():
    pair = atv.potentials.pair.BornGauss(_COEFFS, 5, special=(0, 0.25, 1))
    assert tuple(pair.special) == (0, 0.25, 1)
    snapshot = pair.coeffs
    assert {k: tuple(v) for k, v in snapshot.items()} == {tuple(sorted(k)): v for k, v in _COEFFS.items()}
    snapshot.clear()
    assert tuple(pair.coeffs[0, 1]) == _COEFFS[1, 0]


def test_shift_is_preserved_when_cutoff_energy_is_zero():
    # At the cutoff r=2, both exponentials are exp(-2).
    row = (1, 1, 1, 2, 1)
    pair = atv.potentials.pair.BornGauss({(0, 0): row}, 2, energy_shift=True)
    assert pair.energy_shift is True
    assert tuple(pair.coeffs[0, 0]) == row


def test_typed_coefficients_require_force_field_types():
    with pytest.raises((ValueError, RuntimeError), match="type_id"):
        _evaluate(typed=False)
