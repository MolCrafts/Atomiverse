"""Force-shifted permanent dipoles, including torques across the periodic boundary."""

from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp, has_domain

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, hybrid sphere dipole,
# periodic 12 x 13 x 14, lj/sf/dipole/sf L C, pair_coeff 1 1 eps 1 scale s,
# skin 0.3, run 0, thermo_modify norm no. Each row stores n, eps, L, C, s,
# three (xyz, q, mu) inputs then pe, evdwl, ecoul, vol * p{xx,yy,zz,xy,xz,yz},
# forces and torques in id order. Two-site rows have zero padding.
PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/pair_lj_sf_dipole_sf.npy")
pytestmark = pytest.mark.skipif(not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")


def sites(pin):
    n = int(pin[0])
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.ortho([12.0, 13.0, 14.0])
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, n + 1, dtype=np.int32))
    atoms.insert("type_id", np.ones(n, np.uint64))
    atoms.insert("mass", np.ones(n))
    for key, values in zip(("x", "y", "z", "charge", "mux", "muy", "muz"), pin[5:26].reshape(3, 7).T, strict=True):
        atoms.insert(key, values[:n].copy())
    frame["atoms"] = atoms
    return frame


def install(driver, pin):
    eps, lj, coul, scale = pin[1:5]
    pair = atv.potentials.pair
    term = pair.LJSFDipoleSF([pair.LJTypeCoeff(1, 1, eps, 1.0)], lj, coul, scale)
    driver.set_neighbor(atv.neighbor.NeighborList(term.neighbor_cutoff, 0.3))
    driver.set_evaluator(term)
    return driver


def observables(frame):
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    vectors = [np.column_stack([atoms[p + a] for a in "xyz"])[order].ravel() for p in ("f", "tq")]
    meta = frame.meta
    terms = [meta["energy_point_" + k] for k in ("lj", "qq", "qmu", "mumu")]
    return np.r_[meta["energy"], meta["energy_pair"], terms[0], sum(terms[1:]), meta["stress"], *vectors]


@pytest.mark.parametrize("case", range(len(PINS)))
def test_run_matches_periodic_pin(case):
    pin = PINS[case]
    frame = sites(pin)
    install(atv.Evaluate(units="lj"), pin).run(frame)
    size = 3 * int(pin[0])
    expected = np.r_[pin[26], pin[26:35], pin[35 : 35 + size], pin[44 : 44 + size]]
    np.testing.assert_allclose(observables(frame), expected, rtol=1e-8, atol=0)


def test_run_rotates_displacement_moments_and_torques_together():
    # The two-site image pin has a noncentral force. A cyclic permutation
    # rotates both moments, and the virial follows the unsymmetrized outer product of d and F.
    pin = PINS[5].copy()
    atoms = pin[5:26].reshape(3, 7)
    atoms[:2, :3] = np.roll(atoms[:2, :3], 1, axis=1)
    atoms[:2, 4:] = np.roll(atoms[:2, 4:], 1, axis=1)
    frame = sites(pin)
    frame.box = molpy.Box.ortho([14.0, 12.0, 13.0])
    forces = np.roll(pin[35:41].reshape(2, 3), 1, axis=1)
    torque = np.roll(pin[44:50].reshape(2, 3), 1, axis=1)
    d = np.array([0.54, 1.32, 0.53])
    virial = np.outer(d, forces[0])
    expected = np.r_[
        pin[26], pin[26:29], np.diag(virial), virial[np.triu_indices(3, 1)], forces.ravel(), torque.ravel()
    ]
    driver = install(atv.Evaluate(units="lj"), pin)
    for _ in range(2):
        driver.run(frame)
        actual = observables(frame)
        np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0)
        # Two order-one moments cancel orbital torque to double precision.
        np.testing.assert_allclose(np.cross(d, actual[10:13]) + actual[16:19] + actual[19:22], 0, atol=1e-14)


def test_run_splits_multipole_energies():
    frame = sites(PINS[0])
    install(atv.Evaluate(units="lj"), PINS[0]).run(frame)
    terms = [frame.meta["energy_point_" + key] for key in ("qq", "qmu", "mumu")]
    electric, qq, mm = PINS[2:5, 28]
    np.testing.assert_allclose(terms, [qq, electric - qq - mm, mm], rtol=1e-8, atol=0)


def test_electrostatics_reads_both_orders_and_preserves_explicit_radius():
    pair = atv.potentials.pair
    term = pair.LJSFDipoleSF([pair.LJTypeCoeff(i, i, 1.0, 1.0) for i in (1, 2)], 2.5, 3.0)
    term.set_electrostatics(1, 2, 0.5, 2.0)
    assert term.electrostatics(1, 2) == term.electrostatics(2, 1) == (0.5, 2.0)
    term.set_electrostatics(2, 1, 0.25)
    assert term.electrostatics(1, 2) == term.electrostatics(2, 1) == (0.25, 2.0)
    assert (term.scale, term.cut_coul) == (1.0, 3.0)


def test_run_uses_symmetric_electrostatic_override():
    pin = PINS[0]
    frame = sites(pin)
    frame["atoms"].insert("type_id", np.array([1, 2, 1], np.uint64))
    pair = atv.potentials.pair
    term = pair.LJSFDipoleSF([pair.LJTypeCoeff(i, i, 0.73, 1.0) for i in (1, 2)], 2.5, scale=0.0)
    for i, j in ((1, 1), (2, 1)):
        term.set_electrostatics(i, j, 0.81, 3.0)
    assert term.neighbor_cutoff == 3.0
    driver = atv.Evaluate(units="lj")
    driver.set_neighbor(atv.neighbor.NeighborList(term.neighbor_cutoff, 0.3))
    driver.set_evaluator(term)
    driver.run(frame)
    np.testing.assert_allclose(observables(frame), np.r_[pin[26], pin[26:]], rtol=1e-8, atol=0)


if has_domain("md"):

    def test_md_recomputes_torques_after_moment_edit():
        frame = sites(PINS[0])
        for axis in "xyz":
            frame["atoms"].insert("v" + axis, np.zeros(3))
        driver = install(atv.md.MD(dt=0.001, units="lj"), PINS[0])
        driver.run(frame, 0)
        np.testing.assert_allclose(observables(frame), np.r_[PINS[0, 26], PINS[0, 26:]], rtol=1e-8, atol=0)
        for axis in "xyz":
            frame["atoms"].insert("mu" + axis, np.zeros(3))
        driver.run(frame, 0)
        # LJ and charge-only pins have the same coordinates as the mixed case.
        expected = PINS[1, 26:] + PINS[3, 26:]
        np.testing.assert_allclose(observables(frame), np.r_[expected[0], expected], rtol=1e-8, atol=0)
