"""Pair evaluator parameters checked against closed-form energies."""

from __future__ import annotations

import math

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


@pytest.mark.parametrize("style,args", [(LJSoft, (1, 1, 3)), (CoulSoft, (3, 1))])
def test_soft_lambda_validation(style, args):
    pair = style(*args, p=0.5, lambda_=0.25)
    for bad in (-0.01, 1.01, math.nan, math.inf, -math.inf, 1):
        with pytest.raises(ValueError, match="lambda_"):
            style(*args, p=0.5, lambda_=bad)
        with pytest.raises(ValueError, match="lambda_"):
            pair.lambda_ = bad
        assert pair.lambda_ == 0.25


def _soft_driver(driver, device, *terms):
    sim = driver(device=device, units="lj")
    sim.set_neighbor(NeighborList(3, 0.3))
    if driver is MD:
        sim.set_integrator(VelocityVerlet(0.01))
    for term in terms:
        sim.set_evaluator(term)
    return sim


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("driver", [Evaluate, MD])
def test_soft_first_attachment_rejected_during_run(device, driver):
    sim = _soft_driver(driver, device, WCA(1, 1))
    pair = LJSoft(1, 1, 3)
    steps = (0,) if driver is MD else ()

    class ReentrantFrame:
        def _ffi_frameref_capsule(self):
            sim.set_evaluator(pair)
            pytest.fail("attached a soft pair during a run")

    with pytest.raises(RuntimeError, match="cannot attach a soft pair during a run"):
        sim.run(ReentrantFrame(), *steps)
    sim.set_evaluator(pair)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("driver", [Evaluate, MD])
@pytest.mark.parametrize("power", [1, 2])
def test_soft_derivatives_follow_each_mounted_coupling(device, driver, power):
    lj = LJSoft(1, 1, 3, p=power)
    coul = CoulSoft(3, 1, p=power)
    sim = _soft_driver(driver, device, lj, coul)
    frame = _frame([(0, 0, 0), (1, 0, 0)], [0, 0], [1, -1])
    args = (frame, 0) if driver is MD else (frame,)
    for coupling in (0, 0.25, 0.5, 0.75, 1, 0.25):
        lj.lambda_ = coupling
        coul.lambda_ = 1 - coupling
        sim.run(*args)
        s = 1 + 0.5 * (1 - coupling) ** power
        t = 1 + 0.5 * coupling**power
        v = 4 * (s**-2 - s**-1) - _lj(3, 1, 1)
        w = 1 / 3 - t ** (-1 / 6)
        dl = 2 * power * (1 - coupling) ** (power - 1) * (2 / s**3 - 1 / s**2)
        dc = -power * coupling ** (power - 1) * t ** (-7 / 6) / 12
        assert lj.dU_dlambda() == pytest.approx(v + coupling * dl, rel=1e-9)
        assert coul.dU_dlambda() == pytest.approx(w + (1 - coupling) * dc, rel=1e-9)
        assert float(frame.meta["energy"]) == pytest.approx(
            coupling * v + (1 - coupling) * w, rel=1e-9
        )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("driver", [Evaluate, MD])
def test_soft_derivative_lifetime(device, driver):
    pair = CoulSoft(3, 1)
    sim = _soft_driver(driver, device, pair)
    steps = (0,) if driver is MD else ()
    with pytest.raises(RuntimeError):
        pair.dU_dlambda()
    with pytest.raises(RuntimeError, match="attached"):
        sim.set_evaluator(pair)
    with pytest.raises(RuntimeError, match="attached"):
        _soft_driver(driver, device, pair)
    xyz = [(0, 0, 0), (1, 0, 0)]
    frame = _frame(xyz, [0, 0], [0, -1])
    sim.run(frame, *steps)
    with pytest.raises(ValueError):
        pair.lambda_ = math.nan
    assert pair.dU_dlambda() == 0
    pair.lambda_ = 0
    pair.lambda_ = 1
    with pytest.raises(RuntimeError):
        pair.dU_dlambda()
    sim.run(frame, *steps)
    with pytest.raises(RuntimeError, match="charge"):
        sim.run(_frame(xyz, [0, 0], None), *steps)
    with pytest.raises(RuntimeError):
        pair.dU_dlambda()
    sim.run(frame, *steps)
    assert pair.dU_dlambda() == 0
    del sim
    with pytest.raises(RuntimeError):
        pair.dU_dlambda()
    sim = _soft_driver(driver, device, pair, LJSoft(1, 1, 3))
    sim.run(frame, *steps)
    assert float(frame.meta["energy"]) == pytest.approx(-_lj(3, 1, 1), rel=1e-9)


@pytest.mark.parametrize("device", DEVICES)
def test_soft_lambda_refreshes_first_verlet_kick(device):
    def step(change):
        pair = LJSoft(1, 1, 3)
        sim = _soft_driver(MD, device, pair)
        sim.build()
        frame = _frame([(0, 0, 0), (1, 0, 0)], [0, 0], None)
        if change:
            pair.lambda_ = 0
            sim.run(frame, 0)
            pair.lambda_ = 1
        sim.run(frame, 0)
        assert frame["atoms"]["fx"][0] == pytest.approx(-24, rel=1e-9)
        sim.run(frame, 1)
        return np.column_stack([frame["atoms"][key] for key in ("x", "vx")])

    np.testing.assert_allclose(step(True), step(False), rtol=1e-9, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("style,args", [(LJSoft, (1, 1, 3)), (CoulSoft, (3, 1))])
def test_soft_verlet_replays_changed_couplings(device, style, args):
    xyz = [(0, 0, 0), (0.875, 0.625, 0.375)]
    frame = _frame(xyz, [0, 0], [1, -1])
    reference = _frame(xyz, [0, 0], [1, -1])
    pair = style(*args, p=2)
    sim = _soft_driver(MD, device, pair)
    # A fresh CPU driver starts each segment without a cached half-kick.
    # Revisit earlier couplings so CUDA also replays their captured graphs.
    for coupling in (0.25, 1, 0, 0.75, 0.25, 1):
        expected = style(*args, p=2, lambda_=coupling)
        cpu = _soft_driver(MD, "cpu", expected)
        cpu.run(reference, 4)
        pair.lambda_ = coupling
        sim.run(frame, 4)
        for key in ("x", "y", "z", "vx", "vy", "vz", "fx", "fy", "fz"):
            np.testing.assert_allclose(
                frame["atoms"][key], reference["atoms"][key], rtol=1e-9, atol=0
            )
        assert frame.meta["energy"] == pytest.approx(
            reference.meta["energy"], rel=1e-9, abs=0
        )
        assert pair.dU_dlambda() == pytest.approx(
            expected.dU_dlambda(), rel=1e-9, abs=0
        )
