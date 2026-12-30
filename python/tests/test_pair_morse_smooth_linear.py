"""Force-shifted Morse energy, force and pair virial through the public drivers."""

import gc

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


def test_evaluate_uniform_constructor():
    # Same deck, one 00 pair at r0 - 0.25: pe, first fx and volume times pressure xx.
    pair = atv.potentials.pair.MorseSmoothLinear(1.25, 1.5, 1.25, 2.75)
    result = _evaluate(pair, [[1, 3, 4], [2, 3, 4]], None)
    energy, fx, xx = -0.1228370786427827, -2.836120612567857, 2.836120612567857
    np.testing.assert_allclose(result, [energy, energy, fx, 0, 0, -fx, 0, 0, xx, 0, 0, 0, 0, 0], rtol=1e-8, atol=0)


def test_md_retains_temporary_after_type_exchange():
    swapped = {(1 - i, 1 - j): v for (i, j), v in _COEFFS.items()}
    result = _evaluate(
        atv.potentials.pair.MorseSmoothLinear(swapped, 3.75), types=1 - np.array(_TYPES), driver=atv.md.MD
    )
    np.testing.assert_allclose(result, [_ENERGY, _ENERGY, *_FORCES], rtol=1e-8, atol=0)


def test_typed_coefficients_require_type_ids():
    with pytest.raises((ValueError, RuntimeError), match="type_id"):
        _evaluate(atv.potentials.pair.MorseSmoothLinear(_COEFFS, 3.75), types=None)


def test_coeffs_returns_resolved_copy():
    pair = atv.potentials.pair.MorseSmoothLinear(_COEFFS, 3.75, special=(0, 0, 0.5))
    snapshot = pair.coeffs
    snapshot.clear()
    assert tuple(pair.coeffs[1, 1]) == (*_COEFFS[1, 1], 3.75)
    assert tuple(pair.special) == (0, 0, 0.5)
    with pytest.raises(AttributeError):
        pair.cutoff = 3
