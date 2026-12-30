"""Terminal identity exchange with typed higher-order interactions."""

import math
from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MC", "ATV_BUILD_POTENTIALS")

# OpenMM 8.6.1.dev-b399af4 Reference, Context.getState(energy=True, forces=True,
# groups=mask). Both endpoints in the order below, energy followed by flattened
# forces (kcal/mol, kcal/mol/Å). All forces periodic. The inputs below in Å
# correspond to nm / 0.1. Bond (0.34 nm, 400), angle (1.87 rad, 55), periodic
# torsions (3, 0.37, 2.3) and (2, pi, 1.7), in kJ/mol and nm. CutoffPeriodic
# LJ only, 1 nm, zero charges, no exceptions, switching or tail correction.
_MASKS = (1, 2, 4, 8, 16, 19, 21, 25, 31)
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/identity_exchange.npy")
_TOPOLOGY = {
    "bonds": [(0, 2), (2, 1), (2, 3), (3, 4), (2, 5)],
    "angles": [(0, 2, 3), (1, 2, 3), (0, 2, 1)],
    "dihedrals": [(0, 2, 3, 4), (1, 2, 3, 4)],
    "impropers": [(0, 2, 3, 5), (1, 2, 3, 5)],
}


def _frame():
    frame = molpy.Frame()
    frame.meta["units_style"] = "real"
    frame.box = molpy.Box.cube(30.0)
    atoms = molpy.Block()
    atoms.insert("tag", np.array([83, 17, 41, 101, 29, 67, 53], dtype=np.int32))
    atoms.insert("mass", np.array([1.008, 18.998, 12.011, 12.011, 15.999, 14.007, 39.948]))
    atoms.insert("type_id", np.array([0, 1, 2, 2, 2, 2, 2], dtype=np.uint32))
    atoms.insert("atomic_number", np.array([1, 9, 6, 6, 8, 7, 18], dtype=np.uint32))
    atoms.insert("charge", np.array([0.2, -0.2, 0, 0, 0, 0, 0]))
    xyz = np.array(
        [
            [7.2, 11.9, 10.8],
            [10.8, 7.3, 12.2],
            [10, 10, 10],
            [13.4, 10.6, 10.4],
            [15.6, 12.8, 9.1],
            [10.3, 10.3, 6.6],
            [4.3, 12.1, 11.1],
        ]
    )
    for d, key in enumerate("xyz", 1):
        atoms.insert(key, xyz[:, d - 1].copy())
        atoms.insert("v" + key, d * np.arange(7.0))
        atoms.insert("i" + key, np.array([d, -d, 0, 0, 0, 0, 0], dtype=np.int32))
    frame["atoms"] = atoms
    for name, rows in _TOPOLOGY.items():
        block = molpy.Block()
        for key, values in zip("ijkl", zip(*rows, strict=True), strict=False):
            block.insert("atom" + key, np.array(values, dtype=np.uint32))
        block.insert("type_id", np.zeros(len(rows), dtype=np.uint32))
        frame[name] = block
    return frame


def _configure(driver, mask):
    p = atv.potentials
    if mask & 1:
        driver.set_evaluator(p.bond.Harmonic([400 / (2 * 100 * 4.184)], [3.4]))
    if mask & 2:
        driver.set_evaluator(p.angle.Harmonic([55 / (2 * 4.184)], [1.87]))
    if mask & 4:
        driver.set_evaluator(p.dihedral.Charmm([2.3 / 4.184], [3], [0.37]))
    if mask & 8:
        driver.set_evaluator(p.improper.Cvff([1.7 / 4.184], [-1], [2]))
    if mask & 16:
        eps = [0.2, 1.2, 0.55]
        coeff = [
            p.pair.LJTypeCoeff(i, j, math.sqrt(e * eps[j]) / 4.184, 2.7) for i, e in enumerate(eps) for j in range(i, 3)
        ]
        driver.set_neighbor(atv.neighbor.NeighborList(10.0, 2.5))
        driver.set_evaluator(p.pair.LJCut(coeff, 10.0, energy_shift=False, s12=1.0, s13=1.0, s14=1.0))


def _check_endpoint(frame, mask, endpoint):
    reference = _PINS[_MASKS.index(mask), endpoint]
    sample = frame.copy()
    driver = atv.Evaluate(units="real")
    _configure(driver, mask)
    driver.run(sample)
    forces = np.column_stack([sample["atoms"]["f" + k] for k in "xyz"])
    actual = np.r_[sample.meta["energy"], forces.ravel()]
    np.testing.assert_allclose(actual[reference != 0], reference[reference != 0], rtol=1e-8, atol=0)
    np.testing.assert_allclose(actual[reference == 0], 0, rtol=0, atol=1e-10)


@pytest.mark.parametrize("mask", _MASKS[:5])
def test_identity_exchange_force_groups(mask):
    frame = _frame()
    _check_endpoint(frame, mask, 0)
    atoms = frame["atoms"]
    for key in ("x", "y", "z", "ix", "iy", "iz"):
        atoms.insert(key, np.asarray(atoms[key])[[1, 0, 2, 3, 4, 5, 6]])
    frame["atoms"] = atoms
    _check_endpoint(frame, mask, 1)


@pytest.mark.parametrize("mask", _MASKS[5:])
def test_identity_exchange_metropolis(mask):
    frame = _frame()
    temperature = 1e-4
    energies = _PINS[_MASKS.index(mask), :, 0]
    assert energies[0] > energies[1]
    assert math.exp((energies[1] - energies[0]) / (0.00198720425864 * temperature)) == 0
    mc = atv.montecarlo.MC(temperature, 42, units="real")
    mc.set_mover(atv.montecarlo.AtomIdentityExchangeMove(pairs=[(83, 17)]))
    _configure(mc, mask)
    expected = {
        (name, key): np.asarray(frame[name][key]).copy() for name in ("atoms", *_TOPOLOGY) for key in frame[name]
    }
    box = np.asarray(frame.box.matrix).tobytes()
    for trial, endpoint in enumerate((0, 1, 1)):
        count = int(trial > 0)
        assert mc.run(frame, count) == count
        assert (mc.attempts(), mc.accepts()) == (trial, endpoint)
        assert mc.current_energy() == frame.meta["energy"]
        assert mc.current_energy() == pytest.approx(energies[endpoint], rel=1e-8, abs=0)
        assert np.asarray(frame.box.matrix).tobytes() == box
        for (name, key), values in expected.items():
            if trial == 1 and key in ("x", "y", "z", "ix", "iy", "iz"):
                values[[0, 1]] = values[[1, 0]]
            assert np.asarray(frame[name][key]).tobytes() == values.tobytes(), (name, key)
        for k in "xyz":
            np.testing.assert_array_equal(frame["atoms"]["f" + k], 0)
        _check_endpoint(frame, mask, endpoint)
