"""Typed cutoff LJ mixing through the public Evaluate entry point."""

from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, atom_style charge,
# periodic 10 x 11 x 12, input below, neighbor 0.3 bin, thermo_modify norm no,
# run 0. Outer to inner: lj/cut then lj/cut/coul/long 2.75, pair_modify mix
# in _RULES order, shift yes then no, tail no. Long uses table 12 tabinner
# 0.75, ewald 1e-14, gewald 0.55 kmax/ewald 16 16 16. Columns: pe, epair,
# evdwl, ecoul, elong, tag-ordered f, vol * (pxx, pyy, pzz, pxy, pxz, pyz).
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/lj_mixing.npy")
_RULES = ("arithmetic", "geometric", "sixthpower")
_XYZ = [[0.25, 2, 2], [9, 2.375, 2.25], [1.25, 2.875, 2.5], [4.125, 3, 2.625], [6, 8, 8]]
_PAIR = atv.potentials.pair


def _evaluate(fused, rule, shift, override, radius=3.25):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.ortho([10.0, 11.0, 12.0])
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, 6, dtype=np.int32))
    atoms.insert("mass", np.ones(5))
    atoms.insert("type_id", np.array([1, 2, 3, 3, 1], dtype=np.uint64))
    atoms.insert("charge", np.array([0.5, -0.75, 0.25, 0, 0]))
    for axis, column in zip("xyz", np.array(_XYZ).T, strict=True):
        atoms.insert(axis, column.copy())
    frame["atoms"] = atoms
    row = _PAIR.LJTypeCoeff
    rows = [row(1, 1, 0.8, 0.875, 2.5), row(2, 2, 1.3, 1.125, 1.5), row(3, 3, 0.6, 1.0, 3.25)]
    cross = row(1, 3, 0.9, 1.05, 1.75 if shift else None)
    if not override:
        rows.append(cross)
    options = {} if rule is None else {"mix": rule}
    if fused:
        pair = _PAIR.LJCutCoulLong(rows, 0.55, 2.75, **options)
        pair.set_energy_shift(shift)
    else:
        pair = _PAIR.LJCut(rows, 2.75, energy_shift=shift, **options)
    assert pair.mix == (rule or "arithmetic")
    if override:
        pair.set_type_coeff(cross)
    sim = atv.Evaluate(device="cpu", units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(radius, 0.3))
    sim.set_evaluator(pair)
    if fused:
        sim.set_evaluator(atv.longrange.KSpaceEwald(0.55, 1e-16))
    sim.run(frame)
    atoms = frame["atoms"]
    forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])[np.argsort(atoms["tag"])]
    return np.r_[frame.meta["energy"], frame.meta["energy_pair"], forces.ravel(), frame.meta["stress"]]


@pytest.mark.parametrize(
    "rule, shift, override",
    [(None, True, False), ("geometric", True, False), ("sixthpower", True, False), ("arithmetic", False, True)],
)
def test_evaluate_mixed_pairs(rule, shift, override):
    index = 2 * _RULES.index(rule or "arithmetic") + int(not shift)
    plain = _evaluate(False, rule, shift, override)
    fused = _evaluate(True, rule, shift, override)
    for result, pin in [(plain, _PINS[index]), (fused, _PINS[index + 6])]:
        np.testing.assert_allclose(result, np.r_[pin[:2], pin[5:]], rtol=1e-8, atol=0)
        np.testing.assert_array_equal(result[14:17], 0)
    ref = _PINS[index + 6]
    np.testing.assert_allclose([plain[0], fused[0] - plain[0]], [ref[2], ref[3] + ref[4]], rtol=1e-8, atol=0)


@pytest.mark.parametrize("style,args", [(_PAIR.LJCut, (2.75,)), (_PAIR.LJCutCoulLong, (0.55, 2.75))])
def test_constructor_rejects_invalid_mixing(style, args):
    rows = [_PAIR.LJTypeCoeff(1, 1, 1, 1)]
    with pytest.raises(ValueError, match="mix"):
        style(rows, *args, mix="unknown")
    with pytest.raises(ValueError, match="coefficient"):
        style([], *args)
    with pytest.raises(AttributeError):
        style(rows, *args).mix = "geometric"


@pytest.mark.parametrize("fused", [False, True])
def test_evaluate_rejects_short_neighbor_cutoff(fused):
    with pytest.raises(RuntimeError, match="cutoff"):
        _evaluate(fused, "sixthpower", True, False, radius=2.75)
