"""Public table constructors and lifetime in local drivers."""

import gc

import atomiverse as atv
import molpy
import numpy as np
import pytest
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import Table


def test_table_columns():
    assert atv.potentials.pair.Table is Table
    pair = Table([1, 2], [1, 2], [3, 4], 7, cutoff=1.8, fprime=(0, 1))
    assert pair.cutoff == 1.8
    with pytest.raises(AttributeError):
        pair.cutoff = 2
    with pytest.raises(ValueError, match="equal columns"):
        Table([1, 2], [1], [3, 4], 2)


@pytest.mark.parametrize("driver", [atv.md.MD, atv.Evaluate])
def test_table_retained_by_driver(driver):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(12.0)
    atoms = molpy.Block()
    atoms.insert("tag", np.array([1, 2], dtype=np.int32))
    atoms.insert("mass", np.ones(2))
    atoms.insert("type_id", np.array([1, 0], dtype=np.uint64))
    atoms.insert("x", np.array([4.0, 6.0]))
    atoms.insert("y", np.full(2, 4.0))
    atoms.insert("z", np.full(2, 4.0))
    frame["atoms"] = atoms
    diag = ([1, 2], [1, 2], [1, 2], None, None, True)
    cross = ([1, 3], [1, 9], [2, 12], None, None, True)
    sim = driver(device="cpu", units="lj")
    sim.set_neighbor(NeighborList(3, 0.3))
    sim.set_evaluator(Table({(0, 0): diag, (0, 1): cross, (1, 1): diag}, 2))
    gc.collect()
    if driver is atv.md.MD:
        sim.set_integrator(VelocityVerlet(1e-5))
        sim.run(frame, 0)
    else:
        sim.run(frame)
    assert frame.meta["energy"] == 4
    rows = np.argsort(frame["atoms"]["tag"])
    np.testing.assert_array_equal(frame["atoms"]["fx"][rows], [-5.5, 5.5])


# LAMMPS 22 Jul 2025 (2025.7.22.4.0), units lj, pair_style table spline 5,
# N 5 with the rows below. pe = epair (thermo_modify norm no), gather_atoms f
# in tag order and compute pressure NULL pair multiplied by 12*13*14.
_RADII = [0.75, 1.12, 1.74, 2.34, 3.0]
_ENERGY = np.array([3.7, 1.6, 0.8, -0.31, 0.17])
_FORCE = np.array([4.2, 2.6, -0.44, 0.93, -0.22])
_COEFFS = {
    (0, 0): (_RADII, _ENERGY.tolist(), _FORCE.tolist(), 3.0, (-3.2, 1.7), False),
    (0, 1): (_RADII, (0.7 * _ENERGY).tolist(), (0.7 * _FORCE).tolist(), 2.5, (-1.8, 0.6), False),
    (1, 1): (_RADII, (1.3 * _ENERGY).tolist(), (1.3 * _FORCE).tolist(), 3.0, None, True),
}
_XYZ = np.array([[0.25, 2.1, 2.2], [9.42, 2.7, 1.9], [4, 1.1, 6.4], [4.8, 3.39, 6.8], [6, 8, 11], [7.1, 8.42, 11.34]])
_TYPES = [0, 0, 1, 0, 1, 1]
_FIRST = np.array(
    [
        [-0.2471319160596826, 0.05239545923526841, -0.02619772961763422],
        [-0.1940237920292254, -0.5553931046836579, -0.09701189601461259],
        [-3.877938947946415, -1.4806675983068132, -1.1986356748198008],
    ]
)
_BOX = np.array([12.0, 13.0, 14.0])


def _evaluate_table(driver, pair, xyz, types):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.ortho(_BOX.tolist())
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, len(types) + 1, dtype=np.int32))
    atoms.insert("mass", np.ones(len(types)))
    atoms.insert("type_id", np.array(types, dtype=np.uint64))
    for key, column in zip("xyz", np.asarray(xyz, dtype=float).T, strict=True):
        atoms.insert(key, column.copy())
    frame["atoms"] = atoms
    sim = driver(device="cpu", units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(pair.cutoff, 0.3))
    sim.set_evaluator(pair)
    if driver is atv.md.MD:
        sim.set_integrator(VelocityVerlet(1e-5))
        sim.run(frame, 0)
    else:
        sim.run(frame)
    rows = np.argsort(frame["atoms"]["tag"])
    forces = np.column_stack([frame["atoms"]["f" + axis][rows] for axis in "xyz"])
    return frame.meta, forces


@pytest.mark.parametrize("driver", [atv.Evaluate, atv.md.MD])
def test_spline_mixed_tables(driver):
    pair = atv.potentials.pair.Table(_COEFFS, 5, interpolation="spline")
    meta, forces = _evaluate_table(driver, pair, _XYZ, _TYPES)
    np.testing.assert_allclose([meta["energy"], meta["energy_pair"]], 2.5834989801577177, rtol=1e-8, atol=0)
    np.testing.assert_allclose(forces[::2], _FIRST, rtol=1e-8, atol=0)
    np.testing.assert_allclose(forces[1::2], -_FIRST, rtol=1e-8, atol=0)
    if driver is atv.Evaluate:
        virial = [
            3.721568553915535,
            1.862293325473277,
            0.43848156895928647,
            2.22132799152023,
            1.3219691842955656,
            0.7413028630683596,
        ]
        np.testing.assert_allclose(meta["stress"], virial, rtol=1e-8, atol=0)


@pytest.mark.parametrize("driver", [atv.Evaluate, atv.md.MD])
@pytest.mark.parametrize("index, pe", [(0, 0.11464718260570815), (1, -0.20050467246294937), (2, 2.669356470014959)])
def test_spline_isolated_dimer(driver, index, pe):
    rows = slice(2 * index, 2 * index + 2)
    types = _TYPES[rows]
    xyz = _XYZ[rows]
    r, e, f, cut, fp, rsq = _COEFFS[tuple(sorted(types))]
    pair = atv.potentials.pair.Table(r, e, f, 5, cut, fp, rsq, interpolation="spline")
    meta, forces = _evaluate_table(driver, pair, xyz, types)
    dr = xyz[0] - xyz[1]
    dr -= _BOX * np.rint(dr / _BOX)
    direction = dr / np.linalg.norm(dr)
    np.testing.assert_allclose([meta["energy"], meta["energy_pair"]], pe, rtol=1e-8, atol=0)
    np.testing.assert_allclose(forces, [_FIRST[index], -_FIRST[index]], rtol=1e-8, atol=0)
    np.testing.assert_allclose(forces[0] @ direction, _FIRST[index] @ direction, rtol=1e-8, atol=0)


@pytest.mark.parametrize("distance, types", [(0.75, [0, 0]), (2.5, [0, 1]), (2.7, [1, 0])])
def test_spline_endpoints(distance, types):
    pair = Table(_COEFFS, 5, interpolation="spline")
    meta, forces = _evaluate_table(atv.Evaluate, pair, [[1, 2, 3], [1 + distance, 2, 3]], types)
    pe, fx, xx = (3.7, 4.2, 3.15) if distance == 0.75 else (0.0, 0.0, 0.0)
    np.testing.assert_allclose([meta["energy"], meta["energy_pair"]], pe, rtol=1e-8, atol=0)
    np.testing.assert_allclose(forces, [[-fx, 0, 0], [fx, 0, 0]], rtol=1e-8, atol=0)
    np.testing.assert_allclose(meta["stress"], [xx, 0, 0, 0, 0, 0], rtol=1e-8, atol=0)


@pytest.mark.parametrize("args", [(_RADII, _ENERGY.tolist(), _FORCE.tolist(), 5), (_COEFFS, 5)])
def test_table_interpolation(args):
    assert Table(*args).interpolation == "linear"
    pair = Table(*args, interpolation="spline")
    assert pair.interpolation == "spline"
    with pytest.raises(AttributeError):
        pair.interpolation = "linear"


def test_table_invalid_interpolation():
    with pytest.raises(ValueError, match="linear or spline"):
        Table(_COEFFS, 5, interpolation="cubic")
