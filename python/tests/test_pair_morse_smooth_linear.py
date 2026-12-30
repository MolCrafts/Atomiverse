"""Force-shifted Morse energy, force and pair virial through the public drivers."""

import gc
import math
from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, 12 x 13 x 14 periodic,
# morse/smooth/linear 3.75, pair_coeff rows and input atoms below (types + 1).
# thermo_modify norm no, run 0, pe = epair = evdwl, gather_atoms f by tag,
# compute pressure NULL pair times volume (xx, yy, zz, xy, xz, yz).
_COEFFS = {(0, 0): (1.25, 1.5, 1.25, 2.75), (1, 0): (0.875, 2, 1.5, 3.25), (1, 1): (1.125, 1.75, 1.375)}
_XYZ = [[0.25, 2, 3], [10.875, 2.375, 3.5], [1.375, 3.25, 3.75], [2.75, 2.625, 2.25], [11.5, 1.125, 4.75]]
_TYPES = [0, 1, 0, 1, 1]
_ENERGY = -2.129387756212298
_FORCES = [
    0.32113346137536225,
    0.14756250747637178,
    0.6938082886439483,
    0.4645107597866086,
    -0.5214569767097096,
    0.6277286402162131,
    -0.17826998085563855,
    -0.6673270271977529,
    -0.6547257704831975,
    -0.5752733485066457,
    0.13370836347798198,
    0.4841281071662385,
    -0.03210089179968667,
    0.9075131329531085,
    -1.1509392655432023,
]
_VIRIAL = [
    -2.2533637255860297,
    -1.7402114144235632,
    -2.5544198028295746,
    -0.3801035036414977,
    0.4738313449821083,
    0.7266429513062845,
]


def _evaluate(pair, xyz=_XYZ, types=_TYPES, driver=atv.Evaluate):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.ortho([12.0, 13.0, 14.0])
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, len(xyz) + 1, dtype=np.int32))
    atoms.insert("mass", np.ones(len(xyz)))
    if types is not None:
        atoms.insert("type_id", np.array(types, dtype=np.uint64))
    for axis, values in zip("xyz", np.asarray(xyz, dtype=float).T, strict=True):
        atoms.insert(axis, values.copy())
    frame["atoms"] = atoms
    sim = driver(device="cpu", units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(pair.cutoff, 0.3))
    sim.set_evaluator(pair)
    del pair
    if driver is atv.md.MD:
        gc.collect()
        sim.set_integrator(atv.md.integrator.VelocityVerlet(1e-5))
        sim.run(frame, 0)
    else:
        sim.run(frame)
    atoms = frame["atoms"]
    forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])[np.argsort(atoms["tag"])]
    stress = frame.meta["stress"] if driver is atv.Evaluate else []
    return np.r_[frame.meta["energy"], frame.meta["energy_pair"], forces.ravel(), stress]


def test_evaluate_periodic_mixture():
    result = _evaluate(atv.potentials.pair.MorseSmoothLinear(_COEFFS, 3.75))
    np.testing.assert_allclose(result, [_ENERGY, _ENERGY, *_FORCES, *_VIRIAL], rtol=1e-8, atol=0)
    # Control deck with pair_style morse, pair_modify shift yes. The tangent
    # changes both the total energy and the first x force.
    assert result[0] != pytest.approx(-3.119657355885418)
    assert result[2] != pytest.approx(0.5026396171290657)


def test_md_retains_temporary_after_type_exchange():
    swapped = {(1 - i, 1 - j): v for (i, j), v in _COEFFS.items()}
    result = _evaluate(
        atv.potentials.pair.MorseSmoothLinear(swapped, 3.75), types=1 - np.array(_TYPES), driver=atv.md.MD
    )
    np.testing.assert_allclose(result, [_ENERGY, _ENERGY, *_FORCES], rtol=1e-8, atol=0)


def test_typed_coefficients_require_type_ids():
    with pytest.raises((ValueError, RuntimeError), match="type_id"):
        _evaluate(atv.potentials.pair.MorseSmoothLinear(_COEFFS, 3.75), types=None)


# Same deck and rows as the periodic pin. Dimer rows in (00, 10, 11) order,
# each at r0-0.25, r0, r* ± 0.01 including r*, c-1/32, c and c+1/32.
# Columns are pe (= epair), first fx and volume times pair pressure xx.
_DIMERS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/pair_morse_smooth_linear.npy")


@pytest.mark.parametrize("row,key", list(enumerate(_COEFFS)))
@pytest.mark.parametrize("uniform", [False, True])
def test_evaluate_dimer(row, key, uniform):
    depth, alpha, r0, *override = _COEFFS[key]
    cutoff = override[0] if override else 3.75
    q = math.exp(-alpha * (cutoff - r0))
    minimum = r0 - math.log1p(-q) / alpha
    radii = [r0 - 0.25, r0, minimum - 0.01, minimum, minimum + 0.01, cutoff - 1 / 32, cutoff, cutoff + 1 / 32]
    if uniform:
        pair = atv.potentials.pair.MorseSmoothLinear(depth, alpha, r0, cutoff)
    else:
        pair = atv.potentials.pair.MorseSmoothLinear(_COEFFS, 3.75)
    for k, r in enumerate(radii):
        result = _evaluate(pair, [[1, 3, 4], [1 + r, 3, 4]], None if uniform else key)
        energy, fx, xx = _DIMERS[8 * row + k]
        np.testing.assert_allclose(result[:2], [energy, energy], rtol=1e-8, atol=0)
        np.testing.assert_array_equal(result[[3, 4, 6, 7, 9, 10, 11, 12, 13]], 0)
        # The irrational minimum has zero force analytically. Rounding its
        # coordinate to double precision perturbs both fx and r*fx.
        atol = 16 * np.finfo(float).eps if r == minimum else 0
        np.testing.assert_allclose(result[[2, 5, 8]], [fx, -fx, xx], rtol=1e-8, atol=atol)


def test_coeffs_returns_resolved_copy():
    pair = atv.potentials.pair.MorseSmoothLinear(_COEFFS, 3.75, special=(0, 0, 0.5))
    snapshot = pair.coeffs
    snapshot.clear()
    assert tuple(pair.coeffs[1, 1]) == (*_COEFFS[1, 1], 3.75)
    assert tuple(pair.special) == (0, 0, 0.5)
    with pytest.raises(AttributeError):
        pair.cutoff = 3
