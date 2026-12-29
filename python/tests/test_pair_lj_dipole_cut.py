"""Permanent dipoles in Evaluate and local MD, including periodic ghost torque."""

from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import has_domain

# LAMMPS 22 Jul 2025 Update 4, wheel 2025.7.22.4.0. Hybrid sphere dipole,
# units lj, periodic cube 12, lj/cut/dipole/cut 2.5 3.4, sigma 1.05,
# arithmetic mixing, shift no, skin 0.3. Each case then its cyclic rotation.
# run 0 with thermo_modify norm no. Columns pe, evdwl, ecoul, six pressure
# (NULL pair) components times volume, f and torque by id (zero padded).
PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/pair_lj_dipole_cut.npy")
X = np.array([[0.31, 1.18, 3.20], [-1.03, 2.04, 2.43], [1.07, 3.24, 4.33]])
P = np.array([[0.37, -0.23, 0.51], [-0.41, 0.62, 0.17], [0.13, 0.29, -0.54]])
Z = np.zeros(3)
Q = [0.7, -0.4, -0.3]
CASES = [
    ([0.7, 0.0], [Z, P[1]], 0.0),
    ([0.0, -0.4], [P[0], Z], 0.0),
    ([0.0, 0.0], P[:2], 0.0),
    (Q[:2], [Z, Z], 0.0),
    ([0.0, 0.0], [Z, Z], 0.36),
    (Q, P, 0.36),
    (Q, P, 0.0),
    (Q, [Z] * 3, 0.0),
    ([0.0] * 3, P, 0.0),
]


def sites(q=Q, mu=P, rotation=0, *, charged=True):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(12)
    atoms = molpy.Block()
    n = len(q)
    atoms.insert("tag", np.arange(1, n + 1, dtype=np.int32))
    atoms.insert("type_id", np.ones(n, np.uint64))
    atoms.insert("mass", np.ones(n))
    if charged:
        atoms.insert("charge", np.asarray(q))
    for k, axis in enumerate("xyz"):
        atoms.insert(axis, X[:n, (k + rotation) % 3] % 12)
        atoms.insert("v" + axis, np.zeros(n))
        if mu is not None:
            atoms.insert("mu" + axis, np.asarray(mu)[:, (k + rotation) % 3].copy())
    frame["atoms"] = atoms
    return frame


def install(driver, epsilon=0.36):
    pair = atv.potentials.pair
    term = pair.LJDipoleCut([pair.LJTypeCoeff(1, 1, epsilon, 1.05)], 2.5, 3.4)
    driver.set_neighbor(atv.neighbor.NeighborList(term.neighbor_cutoff, 0.3))
    driver.set_evaluator(term)
    return driver


def vectors(frame, prefix):
    return np.column_stack([frame["atoms"][prefix + axis] for axis in "xyz"])


def check_pin(actual, expected):
    # Exact zeros allow only double-precision roundoff.
    actual, expected = np.asarray(actual), np.asarray(expected)
    np.testing.assert_allclose(actual[expected == 0], 0, atol=1e-14, rtol=0)
    np.testing.assert_allclose(actual[expected != 0], expected[expected != 0], rtol=1e-8, atol=0)


@pytest.mark.parametrize("case", range(len(CASES)))
@pytest.mark.parametrize("rotation", [0, 1])
def test_run_periodic_multipoles(case, rotation):
    q, mu, epsilon = CASES[case]
    n = len(q)
    frame = sites(q, mu, rotation)
    install(atv.Evaluate(units="lj"), epsilon).run(frame)
    pin = PINS[2 * case + rotation]
    meta = frame.meta
    forces = vectors(frame, "f")
    torques = vectors(frame, "tq")
    check_pin([meta["energy"], meta["energy_pair"]], [pin[0]] * 2)
    check_pin(meta["stress"], pin[3:9])
    check_pin(forces, pin[9 : 9 + 3 * n].reshape(n, 3))
    check_pin(torques, pin[18 : 18 + 3 * n].reshape(n, 3))
    terms = [meta["energy_point_" + key] for key in ("lj", "qq", "qmu", "mumu")]
    check_pin([terms[0], sum(terms[1:]), sum(terms)], [pin[1], pin[2], pin[0]])
    if case == 5:
        qq, mm = PINS[[14 + rotation, 16 + rotation], 2]
        check_pin(terms[1:], [qq, PINS[12 + rotation, 2] - qq - mm, mm])
    if n == 2:
        d = np.roll(X[0] - X[1], -rotation)
        np.testing.assert_allclose(np.cross(d, forces[0]) + torques.sum(axis=0), 0, atol=1e-14)
    if rotation:
        base = PINS[2 * case]
        check_pin([meta["energy"]], [base[0]])
        for result, start in [(forces, 9), (torques, 18)]:
            check_pin(result, np.roll(base[start : start + 3 * n].reshape(n, 3), -1, axis=1))


def test_run_refreshes_moments_and_torques():
    frame = sites()
    driver = install(atv.Evaluate(units="lj"))
    driver.run(frame)
    torque = vectors(frame, "tq")[0, 2]
    energies = []
    h = 1e-5
    for angle in (h, -h):
        x, y = P[0, :2]
        for axis, val in zip(
            "xy", (x * np.cos(angle) - y * np.sin(angle), x * np.sin(angle) + y * np.cos(angle)), strict=True
        ):
            updated = P[:, "xyz".index(axis)].copy()
            updated[0] = val
            frame["atoms"].insert("mu" + axis, updated)
        driver.run(frame)
        energies.append(frame.meta["energy"])
    assert torque == pytest.approx((energies[1] - energies[0]) / (2 * h), abs=1e-10)
    for axis in "xyz":
        frame["atoms"].insert("mu" + axis, np.zeros(3))
    driver.run(frame)
    check_pin(vectors(frame, "tq"), np.zeros((3, 3)))
    assert frame.meta["energy_point_mumu"] == 0


@pytest.mark.parametrize("fault", ["missing", "partial", "nonfinite", "partial_torque"])
def test_run_rejects_invalid_fields(fault):
    frame = sites(mu=None if fault in {"missing", "partial"} else P)
    if fault == "partial":
        frame["atoms"].insert("muy", np.ones(3))
    elif fault == "nonfinite":
        frame["atoms"].insert("mux", np.full(3, np.nan))
    elif fault == "partial_torque":
        frame["atoms"].insert("tqx", np.ones(3))
    with pytest.raises((RuntimeError, ValueError), match=r"mux|three components"):
        install(atv.Evaluate(units="lj")).run(frame)


def test_frame_rejects_integer_moments():
    with pytest.raises(ValueError, match=r"mux.*f64"):
        sites()["atoms"].insert("mux", np.ones(3, np.int32))


def test_run_requires_explicit_charge():
    with pytest.raises(RuntimeError, match="requires a charge"):
        install(atv.Evaluate(units="lj")).run(sites(charged=False))


if has_domain("md"):

    def test_md_run_keeps_lab_moments_and_returns_last_torque():
        frame = sites()
        driver = install(atv.md.MD(dt=0.001, units="lj"))
        driver.run(frame, 3)
        np.testing.assert_array_equal(vectors(frame, "mu"), P[np.asarray(frame["atoms"]["tag"]) - 1])
        torque = vectors(frame, "tq")
        install(atv.Evaluate(units="lj")).run(frame)
        check_pin(torque, vectors(frame, "tq"))
