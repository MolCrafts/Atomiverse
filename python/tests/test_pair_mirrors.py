"""Pair evaluator parameters checked against closed-form energies."""

from __future__ import annotations

import math
from itertools import product

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD", "ATV_BUILD_POTENTIALS")

import molpy
from atomiverse._binding import _cpp
from atomiverse.driver import Evaluate
from atomiverse.md import MD
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.bond import Fene
from atomiverse.potentials.pair import (
    WCA,
    Buck,
    CoulCut,
    CoulSoft,
    Dpd,
    LJCut,
    LJSoft,
    LJTypeCoeff,
    Morse,
    Yukawa,
)

DEVICES = ["cpu", "cuda"] if hasattr(_cpp, "_CudaMD") else ["cpu"]
CUTOFF = 8.0
EPS, SIG = 0.01, 3.0


def _frame(xyz, types, charges, bonds=()) -> molpy.Frame:
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    xyz = np.asarray(xyz, dtype=np.float64) + 10.0
    for col, key in enumerate(("x", "y", "z")):
        atoms.insert(key, xyz[:, col].copy())
    atoms.insert("atomic_number", np.full(len(types), 6, dtype=np.uint64))
    atoms.insert("mass", np.full(len(types), 12.0))
    atoms.insert("type_id", np.asarray(types, dtype=np.uint64))
    if charges is not None:
        atoms.insert("charge", np.asarray(charges, dtype=np.float64))
    frame["atoms"] = atoms
    if bonds:
        b = molpy.Block()
        rows = np.asarray(bonds, dtype=np.uint64)
        b.insert("atomi", rows[:, 0].copy())
        b.insert("atomj", rows[:, 1].copy())
        b.insert("type_id", np.zeros(len(rows), dtype=np.uint64))
        frame["bonds"] = b
    frame.box = molpy.Box.cube(40.0)
    return frame


def _energy(frame, *terms) -> float:
    sim = MD()
    sim.set_integrator(VelocityVerlet(0.5))
    sim.set_neighbor(NeighborList(CUTOFF, 1.0))
    for term in terms:
        sim.set_evaluator(term)
    sim.run(frame, 0)
    return float(frame.meta["energy"])


def _lj(r: float, eps: float = EPS, sig: float = SIG) -> float:
    return 4 * eps * ((sig / r) ** 12 - (sig / r) ** 6)


@pytest.mark.parametrize("shift", [True, False])
def test_single_type_energy_shift_switch(shift: bool) -> None:
    r = 3.5
    energy = _energy(_frame([(0, 0, 0), (r, 0, 0)], [0, 0], [0, 0]),
                     LJCut(EPS, SIG, CUTOFF, energy_shift=shift))
    expected = _lj(r) - (_lj(CUTOFF) if shift else 0.0)
    assert energy == pytest.approx(expected, rel=1e-12)


def test_table_explicit_cross_row_overrides_mixing_and_shift_is_per_pair() -> None:
    r = 3.5
    table = LJCut([LJTypeCoeff(0, 0, EPS, SIG), LJTypeCoeff(1, 1, 0.002, 2.5),
                   LJTypeCoeff(0, 1, 0.005, 3.3)], CUTOFF)
    energy = _energy(_frame([(0, 0, 0), (r, 0, 0)], [0, 1], [0, 0]), table)
    assert energy == pytest.approx(_lj(r, 0.005, 3.3) - _lj(CUTOFF, 0.005, 3.3), rel=1e-12)


@pytest.mark.parametrize("shift", [True, False])
def test_table_energy_shift_switch(shift: bool) -> None:
    r = 3.5
    table = LJCut([LJTypeCoeff(0, 0, EPS, SIG)], CUTOFF, energy_shift=shift)
    energy = _energy(_frame([(0, 0, 0), (r, 0, 0)], [0, 0], [0, 0]), table)
    expected = _lj(r) - (_lj(CUTOFF) if shift else 0.0)
    assert energy == pytest.approx(expected, rel=1e-12)


def test_coulomb_constant_and_special_weights() -> None:
    # Chain 0-1-2-3 on x: 1-2 and 1-3 pairs dropped, the 1-4 pair (0, 3) at
    # weight 0.25, with an explicit constant k.
    k = 14.39914
    q = [0.3, -0.1, 0.2, -0.4]
    frame = _frame(
        [(1.5 * i, 0, 0) for i in range(4)], [0] * 4, q, bonds=[(0, 1), (1, 2), (2, 3)]
    )
    energy = _energy(frame, CoulCut(CUTOFF, 0.0, 0.0, 0.25, coulomb=k))
    assert energy == pytest.approx(0.25 * k * q[0] * q[3] / 4.5, rel=1e-12)
    assert math.isfinite(energy)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("driver", [MD, Evaluate])
@pytest.mark.parametrize(
    ("terms", "expected"),
    [
        ((WCA(1, 1),), 1.0),
        ((Dpd(25, 0, 1, 2.5, 0.005),), 11.25),
        ((Yukawa(2, 0.8, 3),), 2 * (math.exp(-0.8) - math.exp(-2.4) / 3)),
        ((Buck(100, 0.25, 1, 3),), 100 * (math.exp(-4) - math.exp(-12)) - 1 + 3**-6),
        (
            (Morse(1.5, 2, 1.1, 3),),
            1.5 * ((1 - math.exp(0.2)) ** 2 - (1 - math.exp(-3.8)) ** 2),
        ),
        ((WCA(1, 1), Fene([30], [1.5])), 1 - 33.75 * math.log(1 - 1 / 2.25)),
        (
            (LJSoft(1, 1, 3, p=2, lambda_=0.5),),
            0.5 * (_lj(1.125 ** (1 / 6), 1, 1) - _lj(3, 1, 1)),
        ),
        ((CoulSoft(3, 1, p=2, lambda_=0.5),), -0.5 * (1.125 ** (-1 / 6) - 1 / 3)),
    ],
)
def test_radial_set_evaluator(device, driver, terms, expected):
    """A unit separation exposes coefficient order, cutoff shift and coupling."""
    bonds = [(0, 1)] if len(terms) == 2 else ()
    frame = _frame([(0, 0, 0), (1, 0, 0)], [0, 0], [1, -1], bonds)
    sim = driver(device=device, units="lj")
    sim.set_neighbor(NeighborList(3, 0.3))
    for term in terms:
        sim.set_evaluator(term)
    if driver is MD:
        sim.set_integrator(VelocityVerlet(1e-5))
        sim.run(frame, 0)
    else:
        sim.run(frame)
    assert float(frame.meta["energy"]) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("driver", [MD, Evaluate])
def test_coul_soft_requires_charge(device, driver):
    frame = _frame([(0, 0, 0), (1, 0, 0)], [0, 0], None)
    sim = driver(device=device, units="lj")
    sim.set_neighbor(NeighborList(3, 0.3))
    sim.set_evaluator(CoulSoft(3, 1))
    if driver is MD:
        sim.set_integrator(VelocityVerlet(1e-5))
    with pytest.raises(RuntimeError, match="charge"):
        if driver is MD:
            sim.run(frame, 0)
        else:
            sim.run(frame)


@pytest.mark.parametrize("driver", [Evaluate, MD])
@pytest.mark.parametrize("gamma", [0.0, 4.5])
def test_dpd_moving_pair(driver, gamma):
    reference = None
    xyz = np.array([(0, 0, 0), (0.75, 0.5, 0.25)])
    tags = np.array([17, 93], dtype=np.int32)
    for device, order in product(DEVICES, ([0, 1], [1, 0])):
        frame = _frame(xyz[order], [0, 0], None)
        frame["atoms"].insert("tag", tags[order])
        for key, v in zip(("vx", "vy", "vz"), (0.25, -0.125, 0.5)):
            frame["atoms"].insert(key, np.array([v, 0.0])[order])
        sim = driver(device=device, units="lj")
        sim.set_neighbor(NeighborList(2.5, 0.3))
        sim.set_evaluator(Dpd(25, gamma, 1, 2.5, 0.005, seed=37291))
        if driver is MD:
            sim.set_integrator(VelocityVerlet(0.005))
            sim.run(frame, 1 if gamma else 0)
        else:
            sim.run(frame)
        forces = np.stack([np.asarray(frame["atoms"][k]) for k in ("fx", "fy", "fz")])
        rows = np.argsort(frame["atoms"]["tag"])
        np.testing.assert_array_equal(np.asarray(frame["atoms"]["tag"])[rows], tags)
        forces = forces[:, rows]
        if gamma == 0:
            r = np.linalg.norm(xyz[1])
            w = 1 - r / 2.5
            assert frame.meta["energy"] == pytest.approx(
                0.5 * 25 * 2.5 * w**2, rel=1e-9
            )
            np.testing.assert_allclose(
                forces[:, 0], -25 * w * xyz[1] / r, rtol=1e-9, atol=0
            )
        assert np.isfinite(forces).all() and np.all(forces != 0)
        np.testing.assert_allclose(forces[:, 0], -forces[:, 1], rtol=1e-9, atol=0)
        if reference is None:
            reference = forces.copy()
        else:
            np.testing.assert_allclose(forces, reference, rtol=1e-9, atol=0)
