"""Boltzmann inversion of fitted bond-length distributions."""

import gc
import math

import atomiverse as atv
import molpy
import numpy as np
import pytest

MIX = [(0.75, 0.375, 1.0), (0.3125, 0.5, 1.625)]
THIRD = [(0.25, 0.35, 0.75), (0.625, 0.45, 1.25), (0.125, 0.5, 1.75)]
ORIGIN = (0.25, 1.125, 2.25)


def _chain(xyz, units="lj"):
    frame = molpy.Frame()
    frame.meta["units_style"] = units
    frame.box = molpy.Box(molpy.core.Cell.matrix(np.diag([12.0, 13.0, 14.0]).tolist()))
    atoms = molpy.Block()
    for axis, values in zip("xyz", np.array(xyz).T, strict=True):
        atoms.insert(axis, values.copy())
    atoms.insert("mass", np.ones(len(xyz)))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    owners = np.arange(len(xyz) - 1, dtype=np.uint32)
    bonds.insert("atomi", owners)
    bonds.insert("atomj", owners + 1)
    bonds.insert("type_id", owners)
    frame["bonds"] = bonds
    return frame


def _check(frame, energy, force, virial):
    for key in ("energy", "energy_bond"):
        assert frame.meta[key] == pytest.approx(energy, rel=1e-8, abs=0)
    actual = np.column_stack([np.asarray(frame["atoms"][k]) for k in ("fx", "fy", "fz")])
    np.testing.assert_allclose(actual, force, rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], virial, rtol=1e-8, atol=0)


def test_run_coincident_atoms():
    # MIX at r=0 and T=0.75: the energy is finite and no direction exists for a force.
    frame = _chain([ORIGIN, ORIGIN])
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_evaluator(atv.potentials.bond.Gaussian(rows=[(0.75, MIX)]))
    driver.run(frame)
    _check(frame, 10.315914288199938, np.zeros((2, 3)), np.zeros(6))


def test_run_periodic_mixed_types_and_temporary_ownership():
    frame = _chain([ORIGIN, (11.5, 1.625, 1.875), (10.625, 1.25, 2.5)])
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_evaluator(atv.potentials.bond.Gaussian([(0.75, MIX), (0.9375, THIRD)]))
    gc.collect()
    driver.run(frame)
    # LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, pair_style zero 3,
    # bond_style gaussian, bond types 1 and 2 in chain order, T=0.75 and 0.9375.
    # run 0, thermo_modify norm no, pe = ebond, gather_atoms f by id and
    # volume times compute pressure NULL bond (xx yy zz xy xz yz).
    forces = np.array(
        [
            [0.44884234947460144, -0.2992282329830676, 0.22442117473730072],
            [0.6875210949344945, 0.7862411377298231, -1.0361093493152265],
            [-1.136363444409096, -0.4870129047467554, 0.8116881745779257],
        ]
    )
    virial = np.array(
        [
            1.3309497759639102,
            0.33224395577156707,
            0.5914630496376913,
            0.20171511691611024,
            -0.5419112717027095,
            -0.41659365283537253,
        ]
    )
    _check(frame, -0.38860621358496505, forces, virial)


def test_run_metal_single_peak_tail():
    # SI definitions of kB and the electron volt. At delta/w=32, exp(-2048)
    # underflows, but -log S = 2048 + log(sqrt(pi/2)) and dU/dr = 4096 kBT.
    thermal = 300 * 1.380649e-23 / 1.602176634e-19
    frame = _chain([(0.0, 0.0, 0.0), (2.0, 0.0, 0.0)], units="metal")
    driver = atv.Evaluate(device="cpu", units="metal")
    driver.set_evaluator(atv.potentials.bond.Gaussian([(300.0, [(1 / 32, 1 / 32, 1.0)])]))
    driver.run(frame)
    fx = 4096 * thermal
    _check(frame, thermal * (2048 + 0.5 * math.log(math.pi / 2)), [[fx, 0, 0], [-fx, 0, 0]], [-2 * fx, 0, 0, 0, 0, 0])


def test_run_two_underflowed_peaks():
    # At r=2 both exponentials are exp(-2048). The common factor cancels,
    # leaving signed slopes +1024 and -1024 weighted in the ratio 1 to 3.
    frame = _chain([(0.0, 0.0, 0.0), (2.0, 0.0, 0.0)])
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_evaluator(atv.potentials.bond.Gaussian([(1.0, [(1 / 32, 1 / 32, 1.0), (3 / 32, 1 / 32, 3.0)])]))
    driver.run(frame)
    energy = 2048 + 0.5 * math.log(math.pi / 2) - math.log(4)
    _check(frame, energy, [[-2048, 0, 0], [2048, 0, 0]], [4096, 0, 0, 0, 0, 0])


def test_rows_are_read_only_snapshots():
    bond = atv.potentials.bond.Gaussian(rows=[(0.75, MIX)])
    rows = bond.rows
    assert rows[0][0] == 0.75
    np.testing.assert_array_equal(rows[0][1], MIX)
    rows[0][1].clear()
    assert len(bond.rows[0][1]) == 2
    with pytest.raises(AttributeError):
        bond.rows = rows
