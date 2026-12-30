"""Pair evaluator parameters checked against closed-form energies."""

from __future__ import annotations

import math
import os
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from _domains import skip_module_unless
from _precision import motion_tolerance, tolerance

skip_module_unless("ATV_BUILD_MD", "ATV_BUILD_POTENTIALS")

import atomiverse as atv
import molpy
from atomiverse._binding import _cpp
from atomiverse.driver import Evaluate
from atomiverse.longrange import CoulLong, KSpaceEwald
from atomiverse.md import MD
from atomiverse.md.barostat import BerendsenBarostat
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


def _energy(frame, *terms, device="cpu") -> float:
    sim = MD(device=device)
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
    energy = _energy(_frame([(0, 0, 0), (r, 0, 0)], [0, 0], [0, 0]), LJCut(EPS, SIG, CUTOFF, energy_shift=shift))
    expected = _lj(r) - (_lj(CUTOFF) if shift else 0.0)
    assert energy == pytest.approx(expected, rel=1e-12)


def test_table_explicit_cross_row_overrides_mixing_and_shift_is_per_pair() -> None:
    r = 3.5
    table = LJCut([LJTypeCoeff(0, 0, EPS, SIG), LJTypeCoeff(1, 1, 0.002, 2.5), LJTypeCoeff(0, 1, 0.005, 3.3)], CUTOFF)
    energy = _energy(_frame([(0, 0, 0), (r, 0, 0)], [0, 1], [0, 0]), table)
    assert energy == pytest.approx(_lj(r, 0.005, 3.3) - _lj(CUTOFF, 0.005, 3.3), rel=1e-12)


@pytest.mark.parametrize("shift", [True, False])
def test_table_energy_shift_switch(shift: bool) -> None:
    r = 3.5
    table = LJCut([LJTypeCoeff(0, 0, EPS, SIG)], CUTOFF, energy_shift=shift)
    energy = _energy(_frame([(0, 0, 0), (r, 0, 0)], [0, 0], [0, 0]), table)
    expected = _lj(r) - (_lj(CUTOFF) if shift else 0.0)
    assert energy == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("pair, args", [(CoulCut, (CUTOFF,)), (CoulLong, (0.32, CUTOFF))])
@pytest.mark.parametrize("shell", ["s12", "s13", "s14"])
@pytest.mark.parametrize("weight", [math.nan, math.inf, -math.inf])
def test_coulomb_constant_and_special_weights_reject_nonfinite_shell(pair, args, shell, weight):
    with pytest.raises(ValueError, match="Coulomb shell weights must be finite"):
        pair(*args, **{shell: weight})


@pytest.mark.parametrize("driver", [MD, Evaluate])
@pytest.mark.parametrize("device", DEVICES)
def test_coulomb_constant_and_special_weights(driver, device) -> None:
    # Chain 0-1-2-3 with spacing 1.5: 1-2 and 1-3 pairs dropped, the 1-4 pair (0, 3) at
    # weight 0.25, with an explicit constant k.
    k = 14.39914
    q = [0.3, -0.1, 0.2, -0.4]
    frame = _frame([(i, i, -0.5 * i) for i in range(4)], [0] * 4, q, bonds=[(0, 1), (1, 2), (2, 3)])
    pair = CoulCut(CUTOFF, 0.0, 0.0, 0.25, coulomb=k)
    sim = driver(device=device, units="lj")
    sim.set_neighbor(NeighborList(CUTOFF, 1.0))
    sim.set_evaluator(pair)
    if driver is MD:
        # Request the step-zero virial without advancing the cell.
        sim.set_integrator(VelocityVerlet(1e-5))
        sim.set_barostat(BerendsenBarostat(0.0, 0.5, 1e-5))
        sim.run(frame, 0)
    else:
        sim.run(frame)
    energy = float(frame.meta["energy"])
    expected = 0.25 * k * q[0] * q[3] / 4.5
    # The coordinates are exact in FP32: the product rounds six times.
    rel = tolerance(device, 1e-12, 6)
    assert energy == pytest.approx(expected, rel=rel)
    # W = U n ⊗ n with unit direction (2, 2, -1) / 3.
    virial = expected * np.array([4, 4, 1, 4, -2, -2]) / 9
    np.testing.assert_allclose(frame.meta["stress"], virial, rtol=rel, atol=0)
    assert math.isfinite(energy)


@pytest.mark.parametrize("driver", [MD, Evaluate])
@pytest.mark.parametrize("device", DEVICES)
def test_coul_long_weights_correct_bare_interaction(driver, device):
    # A neutral chain keeps the reciprocal energy identical for both runs.
    # At unit spacing the bare sums by shell are -3, +1 and -1/3.
    energies = []
    virials = []
    for pair in (CoulLong(0.32, CUTOFF), CoulLong(0.32, CUTOFF, s12=0, s13=0.5, s14=0.25)):
        sim = driver(device=device, units="lj")
        sim.set_neighbor(NeighborList(CUTOFF, 0.5))
        sim.set_evaluator(pair)
        sim.set_evaluator(KSpaceEwald(0.32))
        if driver is MD:
            sim.set_integrator(VelocityVerlet(1e-5))
            sim.set_barostat(BerendsenBarostat(0.0, 0.5, 1e-5))
        for charge in (1.0, 0.5):
            frame = _frame(
                [(i, 0, 0) for i in range(4)],
                [0] * 4,
                [charge, -charge, charge, -charge],
                [(0, 1), (1, 2), (2, 3)],
            )
            if driver is MD:
                sim.run(frame, 0)
            else:
                sim.run(frame)
            energies.append(float(frame.meta["energy"]))
            virials.append(np.asarray(frame.meta["stress"], dtype=np.float64))
    # Only the bare x-directed correction changes between the two runs.
    for i, delta in enumerate((2.75, 2.75 / 4)):
        # Each run sums |q q / r| = 3 + 1 + 1/3 (times q^2), three roundings a term.
        bound = tolerance(device, 1e-12, 2 * 3 * (4 + 1 / 3) * delta / 2.75)
        assert energies[i + 2] - energies[i] == pytest.approx(delta, rel=1e-12, abs=bound)
        np.testing.assert_allclose(virials[i + 2] - virials[i], [delta, 0, 0, 0, 0, 0], rtol=1e-12, atol=bound)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("driver", [MD, Evaluate])
@pytest.mark.parametrize(
    "terms, expected, size",
    [
        ((LJCut(1, 0.75, 3, energy_shift=False),), _lj(1, 1, 0.75), 4 * (6 * 0.75**12 + 3 * 0.75**6)),
        (
            (LJCut([LJTypeCoeff(0, 0, 1, 0.75)], 3, energy_shift=False),),
            _lj(1, 1, 0.75),
            4 * (6 * 0.75**12 + 3 * 0.75**6),
        ),
        ((WCA(1, 1),), 1.0, 4 * (6 + 3) + 1),
        ((Dpd(25, 0, 1, 2.5, 0.005),), 11.25, 3 * 11.25),
        (
            (Yukawa(2, 0.8, 3),),
            2 * (math.exp(-0.8) - math.exp(-2.4) / 3),
            2 * (1.8 * math.exp(-0.8) + 3.4 * math.exp(-2.4) / 3),
        ),
        (
            (Buck(100, 0.25, 1, 3),),
            100 * (math.exp(-4) - math.exp(-12)) - 1 + 3**-6,
            100 * (5 * math.exp(-4) + 13 * math.exp(-12)) + 3,
        ),
        (
            (Morse(1.5, 2, 1.1, 3),),
            1.5 * ((1 - math.exp(0.2)) ** 2 - (1 - math.exp(-3.8)) ** 2),
            1.5 * 2 * ((1 + math.exp(0.2)) + (1 + math.exp(-3.8))),
        ),
        ((WCA(1, 1), Fene([30], [1.5])), 1 - 33.75 * math.log(1 - 1 / 2.25), 37 + 33.75 / (1 - 1 / 2.25)),
        (
            (LJSoft(1, 1, 3, p=2, lambda_=0.5),),
            0.5 * (_lj(1.125 ** (1 / 6), 1, 1) - _lj(3, 1, 1)),
            0.5 * 4 * (6 / 1.125**2 + 3 / 1.125),
        ),
        ((CoulSoft(3, 1, p=2, lambda_=0.5),), -0.5 * (1.125 ** (-1 / 6) - 1 / 3), 3 * 0.5 * (1 + 1 / 3)),
    ],
)
def test_radial_set_evaluator(device, driver, terms, expected, size):
    """A unit separation exposes coefficient order, cutoff shift and coupling.

    ``size`` sums the magnitudes of the energy terms, each times the roundings
    of its power or exponent: what an FP32 pair kernel can resolve.
    """
    bonds = [(0, 1)] if len(terms) == 2 else ()
    frame = _frame([(0, 0, 0), (1, 0, 0)], [0, 0], [1, -1], bonds)
    energy = _radial_energy(device, driver, frame, *terms)
    assert energy == pytest.approx(expected, rel=1e-9, abs=tolerance(device, 1e-12, size))


def _radial_energy(device, driver, frame, *terms, request_stress=False):
    sim = driver(device=device, units="lj")
    sim.set_neighbor(NeighborList(3, 0.3))
    for term in terms:
        sim.set_evaluator(term)
    if driver is MD:
        sim.set_integrator(VelocityVerlet(1e-5))
        if request_stress and device == "cuda":
            # CUDA MD tallies the step-zero virial only for a pressure consumer.
            sim.set_pressure_series(os.devnull, every=1, epsilon_ev=1.0, direction=0)
        sim.run(frame, 0)
    else:
        sim.run(frame)
    return float(frame.meta["energy"])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("driver", [MD, Evaluate])
@pytest.mark.parametrize("pair", [CoulSoft(3, 1), CoulCut(3), CoulLong(0.32, 3)])
def test_coulomb_requires_charge(device, driver, pair):
    frame = _frame([(0, 0, 0), (1, 0, 0)], [0, 0], None)
    sim = driver(device=device, units="lj")
    sim.set_neighbor(NeighborList(3, 0.3))
    sim.set_evaluator(pair)
    if isinstance(pair, CoulLong):
        sim.set_evaluator(KSpaceEwald(0.32))
    if driver is MD:
        sim.set_integrator(VelocityVerlet(1e-5))
    steps = (0,) if driver is MD else ()
    with pytest.raises(RuntimeError, match="charge"):
        sim.run(frame, *steps)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("driver", [MD, Evaluate])
@pytest.mark.parametrize("shift", [None, False, True])
@pytest.mark.parametrize("form", ["scalar", "mixed", "override"])
def test_ljcut_replays_fractional_shift_and_tail(device, driver, shift, form):
    rows = [LJTypeCoeff(0, 0, 1, 1, 2), LJTypeCoeff(1, 1, 0.25, 1.25, 3)]
    diagonal = [(1, 1, 2), (0.25, 1.25, 3)]
    cross = (0.5, 1.125, 2.5)
    if form == "override":
        cross = (0.75, 1.0625, 2.75)
        rows.append(LJTypeCoeff(0, 1, *cross))
    elif form == "scalar":
        cross = (1, 1, 2.25)
        diagonal = [cross, cross]

    args = cross if form == "scalar" else (rows, 2.25)
    options = {} if shift is None else {"energy_shift": shift}
    pair = LJCut(*args, s12=0.5, **options)
    pair.set_tail_correction(True)
    frame = _frame([(0, 0, 0), (1.25, 0, 0)], [1, 0], [0, 0], bonds=[(0, 1)])
    energy = _radial_energy(device, driver, frame, pair, request_stress=True)

    # Atomiverse also permits a shifted pair with the analytic LJ tail.
    tail = (
        sum(
            8 * math.pi * eps * sig**6 * (sig**6 - 3 * rc**6) / (9 * rc**9)
            for eps, sig, rc in [*diagonal, cross, cross]
        )
        / 40**3
    )
    eps, sig, rc = cross
    offset = 0 if shift is False else _lj(rc, eps, sig)
    expected = 0.5 * (_lj(1.25, eps, sig) - offset) + tail
    # The coordinates are exact in FP32; s^12 and s^6 round six and three times.
    sr6 = (sig / 1.25) ** 6
    size = 0.5 * (4 * eps * (6 * sr6 + 3) * sr6 + abs(offset)) + abs(tail)
    assert energy == pytest.approx(expected, rel=1e-9, abs=tolerance(device, 1e-12, size))

    # The offset and tail are position independent. Only the tail contributes
    # to the diagonal virial, in addition to the half-weighted pair.
    virial = 12 * eps * sr6 * (2 * sr6 - 1)
    force = virial / 1.25
    forces = np.column_stack([np.asarray(frame["atoms"][k]) for k in ("fx", "fy", "fz")])
    bound = tolerance(device, 1e-12, 12 * eps * sr6 * (2 * 7 * sr6 + 4))
    np.testing.assert_allclose(forces, [[-force, 0, 0], [force, 0, 0]], rtol=1e-9, atol=bound)
    pressure_tail = (
        sum(16 * math.pi * e * s**6 * (2 * s**6 - 3 * r**6) / (9 * r**9) for e, s, r in [*diagonal, cross, cross])
        / 40**3
    )
    assert frame.meta["stress"] == pytest.approx(
        [virial + pressure_tail, pressure_tail, pressure_tail, 0, 0, 0], rel=1e-9, abs=bound
    )


@pytest.mark.parametrize("style,args", [(LJSoft, (1, 1, 3)), (CoulSoft, (3, 1))])
def test_soft_lambda_validation(style, args):
    pair = style(*args, p=0.5, lambda_=0.25)
    for bad in (-0.01, 1.01, math.nan, math.inf, -math.inf, 1):
        with pytest.raises(ValueError, match="lambda"):
            style(*args, p=0.5, lambda_=bad)
        with pytest.raises(ValueError, match="lambda"):
            pair.set_lambda(bad)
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
    # The soft-core terms are at most 4 (s^-2 + s^-1) + 6 p and 4/3 + p / 12;
    # their powers round three times.
    lj_bound = tolerance(device, 1e-12, 3 * (8 + 6 * power))
    coul_bound = tolerance(device, 1e-12, 3 * (4 / 3 + power / 12))
    for coupling in (0, 0.25, 0.5, 0.75, 1, 0.25):
        lj.set_lambda(coupling)
        coul.set_lambda(1 - coupling)
        sim.run(*args)
        s = 1 + 0.5 * (1 - coupling) ** power
        t = 1 + 0.5 * coupling**power
        v = 4 * (s**-2 - s**-1) - _lj(3, 1, 1)
        w = 1 / 3 - t ** (-1 / 6)
        dl = 2 * power * (1 - coupling) ** (power - 1) * (2 / s**3 - 1 / s**2)
        dc = -power * coupling ** (power - 1) * t ** (-7 / 6) / 12
        assert lj.dU_dlambda() == pytest.approx(v + coupling * dl, rel=1e-9, abs=lj_bound)
        assert coul.dU_dlambda() == pytest.approx(w + (1 - coupling) * dc, rel=1e-9, abs=coul_bound)
        energy = coupling * v + (1 - coupling) * w
        assert float(frame.meta["energy"]) == pytest.approx(energy, rel=1e-9, abs=lj_bound)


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
    with pytest.raises(ValueError, match="lambda must be in"):
        pair.set_lambda(math.nan)
    assert pair.dU_dlambda() == 0
    pair.set_lambda(0)
    pair.set_lambda(1)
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
    # At r = sigma the two terms of 4 cancel, rounded six and three times.
    assert float(frame.meta["energy"]) == pytest.approx(-_lj(3, 1, 1), rel=1e-9, abs=tolerance(device, 1e-12, 36))


@pytest.mark.parametrize("device", DEVICES)
def test_soft_lambda_refreshes_first_verlet_kick(device):
    def step(change):
        pair = LJSoft(1, 1, 3)
        sim = _soft_driver(MD, device, pair)
        sim.build()
        frame = _frame([(0, 0, 0), (1, 0, 0)], [0, 0], None)
        if change:
            pair.set_lambda(0)
            sim.run(frame, 0)
            pair.set_lambda(1)
        sim.run(frame, 0)
        # 48 s^12 - 24 s^6 over r, rounded seven and four times.
        rel = tolerance(device, 1e-9, (48 * 7 + 24 * 4) / 24)
        assert frame["atoms"]["fx"][0] == pytest.approx(-24, rel=rel)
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
    # At r = 1.14 the slopes of the r^-12 and r^-6 terms sum to 24 (2 s^12 + s^6) / r
    # and their curvatures to 4 (156 s^12 + 42 s^6) / r^2; the charges have less.
    r = np.linalg.norm(xyz[1])
    slope = 24 * (2 * r**-12 + r**-6) / r
    curvature = 4 * (156 * r**-12 + 42 * r**-6) / r**2
    coordinate = 11.0
    # A fresh CPU driver starts each segment without a cached half-kick.
    # Revisit earlier couplings so CUDA also replays their captured graphs.
    for segment, coupling in enumerate((0.25, 1, 0, 0.75, 0.25, 1), start=1):
        expected = style(*args, p=2, lambda_=coupling)
        cpu = _soft_driver(MD, "cpu", expected)
        cpu.run(reference, 4)
        pair.set_lambda(coupling)
        sim.run(frame, 4)
        speed = max(np.abs(reference["atoms"][k]).max() for k in ("vx", "vy", "vz"))
        dx, dv = motion_tolerance(
            device,
            4 * segment,
            0.01,
            stiffness=curvature,
            force=slope,
            mass=12.0,
            extent=coordinate,
            speed=speed,
        )
        df = curvature * dx + tolerance(device, 0.0, curvature * coordinate + slope)
        for keys, atol in (("xyz", dx), (("vx", "vy", "vz"), dv), (("fx", "fy", "fz"), df)):
            for key in keys:
                np.testing.assert_allclose(frame["atoms"][key], reference["atoms"][key], rtol=1e-9, atol=atol)
        # The energy moves with the force; dU/dlambda with at most 2 p = 4 times it.
        du = slope * dx + tolerance(device, 0.0, slope * coordinate)
        assert frame.meta["energy"] == pytest.approx(reference.meta["energy"], rel=1e-9, abs=du)
        assert pair.dU_dlambda() == pytest.approx(expected.dU_dlambda(), rel=1e-9, abs=4 * du)


@pytest.mark.parametrize("driver", [Evaluate, MD])
@pytest.mark.parametrize("gamma", [0.0, 4.5])
def test_dpd_moving_pair(driver, gamma):
    reference = None
    xyz = np.array([(0, 0, 0), (0.75, 0.5, 0.25)])
    tags = np.array([17, 93], dtype=np.int32)
    for device, order in product(DEVICES, ([0, 1], [1, 0])):
        frame = _frame(xyz[order], [0, 0], None)
        frame["atoms"].insert("tag", tags[order])
        for key, v in zip(("vx", "vy", "vz"), (0.25, -0.125, 0.5), strict=True):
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
            # w = 1 - r/2.5 rounds as 1: the coordinates are exact in FP32.
            bound = tolerance(device, 1e-12, 25 * 2.5 * w)
            assert frame.meta["energy"] == pytest.approx(0.5 * 25 * 2.5 * w**2, rel=1e-9, abs=bound)
            atol = tolerance(device, 0.0, 3 * 25)
            np.testing.assert_allclose(forces[:, 0], -25 * w * xyz[1] / r, rtol=1e-9, atol=atol)
        assert np.isfinite(forces).all() and np.all(forces != 0)
        np.testing.assert_allclose(forces[:, 0], -forces[:, 1], rtol=1e-9, atol=0)
        if reference is None:
            reference = forces.copy()
        else:
            # The conservative (25) and drag (gamma |v|, |v| < 1) terms, and a random one
            # no larger than the total and these two. A moved pair (at 11) turns them all.
            size = np.linalg.norm(reference[:, 0]) + 2 * (25 + gamma)
            atol = tolerance(device, 0.0, size * (3 + 11 / np.linalg.norm(xyz[1])))
            np.testing.assert_allclose(forces, reference, rtol=1e-9, atol=atol)


@pytest.mark.parametrize("device", DEVICES)
def test_ewald_charged_cell_background_stress(device):
    # Below the first reciprocal shell only the uniform background has stress.
    frame = _frame([(0, 0, 0)], [0], [0.375])
    alpha = 0.01
    sim = Evaluate(device=device, units="lj")
    sim.set_neighbor(NeighborList(CUTOFF, 0.5))
    sim.set_evaluator(CoulLong(alpha, CUTOFF))
    sim.set_evaluator(KSpaceEwald(alpha, 1e-8))
    sim.run(frame)
    bg = -math.pi * 0.375**2 / (2 * alpha**2 * 40**3)
    expected = bg - alpha * 0.375**2 / math.sqrt(math.pi)
    np.testing.assert_allclose(frame.meta["energy"], expected, rtol=1e-12, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], [bg] * 3 + [0] * 3, rtol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_ewald_cubic_jellium_energy_and_virial(device):
    # Cubic Madelung constant from tests/cpu/planewave/internal/test_ewald.cpp.
    # E scales as 1/L, so cubic symmetry gives W_ii = E/3.
    frame = _frame([(0, 0, 0)], [0], [0.375])
    alpha = 0.15
    sim = Evaluate(device=device, units="lj")
    sim.set_neighbor(NeighborList(CUTOFF, 0.5))
    sim.set_evaluator(CoulLong(alpha, CUTOFF))
    sim.set_evaluator(KSpaceEwald(alpha, 1e-14))
    sim.run(frame)
    energy = -2.837297479480619 * 0.375**2 / (2 * 40)
    np.testing.assert_allclose(frame.meta["energy"], energy, rtol=1e-10, atol=0)
    stress = frame.meta["stress"]
    np.testing.assert_allclose(stress[:3], energy / 3, rtol=1e-10, atol=0)
    np.testing.assert_allclose(stress[3:], 0, atol=1e-15)


def test_ewald_tilted_cell_retains_cancelling_modes():
    alpha = 0.4
    unit = 2 * math.pi / 40

    def evaluate(device, radius_squared):
        accuracy = math.exp(-radius_squared * (unit / (2 * alpha)) ** 2)
        frame = _frame([(0, 0, 0), (4, 2, 3)], [0, 0], [1.0, -0.75])
        frame.box = molpy.Box(molpy.core.Cell.matrix([[40, 18, 0], [0, 40, 0], [0, 0, 40]]))
        sim = Evaluate(device=device, units="lj")
        sim.set_neighbor(NeighborList(CUTOFF, 0.5))
        sim.set_evaluator(CoulLong(alpha, CUTOFF))
        sim.set_evaluator(KSpaceEwald(alpha, accuracy))
        sim.run(frame)
        atoms = frame["atoms"]
        order = np.argsort(atoms["charge"])
        forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])
        return np.r_[frame.meta["energy"], forces[order].ravel(), frame.meta["stress"]]

    # In units of 2π/40, (12, 5, 0) gives G = (12, -0.4, 0).
    # Squared radii are multiples of 1/400. Only ±G have radius² 144.16,
    # so crossing this shell adds just their paired structure-factor energy.
    below = evaluate("cpu", 144.159)
    above = evaluate("cpu", 144.161)
    g2 = 144.16 * unit**2
    phase = unit * (12 * 4 - 0.4 * 2)
    structure2 = 1 + 0.75**2 - 1.5 * math.cos(phase)
    expected = 4 * math.pi / 40**3 * math.exp(-g2 / (4 * alpha**2)) * structure2 / g2
    np.testing.assert_allclose(above[0] - below[0], expected, rtol=1e-9, atol=0)

    if "cuda" in DEVICES:
        cpu = evaluate("cpu", 12.05**2)
        cuda = evaluate("cuda", 12.05**2)
        # Self energy alpha q^2 / sqrt(pi) and the pair q q / r at r^2 = 29, three roundings each.
        size = 3 * (alpha * (1 + 0.75**2) / math.sqrt(math.pi) + 0.75 / math.sqrt(29))
        np.testing.assert_allclose(cuda, cpu, rtol=1e-9, atol=tolerance("cuda", 0.0, size))


# OpenMM 8.6.1.dev-b399af4, Reference CustomNonbondedForce, CutoffPeriodic,
# 8 nm cube, rc=3, alpha=0.5, k=1, no switch, tails or exclusions. Interaction
# groups (1,1) and (2,2) use the hard shifted potential. (1,2) uses the
# one-leg Beutler law with the same hard shift and parameter derivative.
# Axes are p, lambda, force group (LJ, Coulomb, both), then U, dU, F by tag,
# and W = unwrapped X.T @ F in xx, yy, zz, xy, xz, yz order.
@pytest.fixture(params=[1, 2])
def soft_cross_deck(request):
    power = request.param
    pins = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/soft_cross.npy")[power - 1]
    xyz = np.array([[0.25, 0.5, 0.75], [1.5, 0.75, 1], [7.125, 1.125, 0.5], [0.875, 2, 1.625], [4, 4, 4]])
    charges = np.array([0.75, -0.5, -0.625, 0.375, 0])
    labels = np.array([1, 1, 2, 2, 2], dtype=np.uint64)
    terms = [LJSoft(0.8, 1, 3, p=power, cross_only=True), CoulSoft(3, 0.875, p=power, cross_only=True)]
    return pins, terms, xyz, charges, labels


@pytest.mark.parametrize("style", [0, 1])
def test_soft_cross_endpoint_difference(soft_cross_deck, style):
    pins, terms, xyz, charges, labels = soft_cross_deck
    frame = _frame(xyz - 10, [0] * 5, charges)
    frame.box = molpy.Box.cube(8.0)
    frame["atoms"].insert("group_mask", labels)
    window = atv.perturbation.SoftCorePerturbation(terms[style], NeighborList(3, 0.3), units="lj")
    for index, (a, b) in enumerate(((0, 0.375), (0.375, 1))):
        ua, da = pins[index, style, :2]
        ub, db = pins[index + 1, style, :2]
        np.testing.assert_allclose(window.run(frame, a, b), [ua, ub, ub - ua, da, db], rtol=1e-8, atol=0)


@pytest.mark.parametrize("driver", [Evaluate, MD])
@pytest.mark.parametrize("mask", [1, 2, 3])
def test_soft_cross_reference(driver, soft_cross_deck, mask):
    pins, terms, xyz, charges, labels = soft_cross_deck
    selected = [i for i in range(2) if mask & (1 << i)]
    sim = _soft_driver(driver, "cpu", *(terms[i] for i in selected))
    steps = (0,) if driver is MD else ()
    for order in (np.arange(5), np.array([3, 0, 4, 2, 1])):
        # Move each site by a different lattice vector in the permuted deck.
        coords = xyz if order[0] == 0 else xyz + 8 * (np.arange(15).reshape(5, 3) % 5 - 2)
        for ref, coupling in zip(pins, (0, 0.375, 1), strict=True):
            frame = _frame(coords[order] - 10, [0] * 5, charges[order])
            frame.box = molpy.Box.cube(8.0)
            frame["atoms"].insert("tag", (order + 1).astype(np.int32))
            frame["atoms"].insert("group_mask", labels[order])
            for i in selected:
                terms[i].set_lambda(coupling)
            sim.run(frame, *steps)
            atoms = frame["atoms"]
            forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])[np.argsort(atoms["tag"])]
            derivatives = [terms[i].dU_dlambda() for i in selected]
            actual = np.r_[
                frame.meta["energy"],
                sum(derivatives),
                forces.ravel(),
                frame.meta["stress"],
                frame.meta["energy_pair"],
                derivatives,
            ]
            expected = np.r_[ref[mask - 1], ref[mask - 1, 0], ref[selected, 1]]
            assert np.all(np.abs(actual - expected) <= np.where(expected == 0, 1e-10, 1e-8 * abs(expected))), (
                actual,
                expected,
            )


@pytest.mark.parametrize("style,args", [(LJSoft, (1, 1, 3)), (CoulSoft, (3, 1))])
def test_soft_cross_selection_and_recovery(style, args):
    term = style(*args, p=0.5, lambda_=0, cross_only=True)
    assert term.cross_only
    with pytest.raises(AttributeError):
        term.cross_only = False
    sim = _soft_driver(Evaluate, "cpu", term)

    def frame(groups):
        result = _frame([(0, 0, 0), (1, 0, 0)], [0, 0], [1, -1])
        if groups is not None:
            result["atoms"].insert("group_mask", np.array(groups, dtype=np.uint64))
        return result

    for invalid in (None, [0, 2], [1, 3], [4, 1]):
        hard = frame([2, 2])
        sim.run(hard)
        assert term.dU_dlambda() == 0
        assert hard.meta["energy"] == pytest.approx(-_lj(3, 1, 1) if style is LJSoft else -2 / 3, rel=1e-8, abs=0)
        with pytest.raises((ValueError, RuntimeError), match="group_mask"):
            sim.run(frame(invalid))
        with pytest.raises(RuntimeError, match="successful run"):
            term.dU_dlambda()
    cross = frame([1, 2])
    sim.run(cross)
    assert cross.meta["energy"] == 0
    assert term.dU_dlambda() != 0
    all_pairs = style(*args, lambda_=0)
    assert not all_pairs.cross_only
    unrelated = frame([3, 3])
    _soft_driver(Evaluate, "cpu", all_pairs).run(unrelated)
    assert unrelated.meta["energy"] == 0


@pytest.mark.parametrize("style,args", [(LJSoft, (1, 1, 3)), (CoulSoft, (3, 1))])
def test_soft_cross_contact_and_cutoff(style, args):
    term = style(*args, lambda_=0, cross_only=True)
    sim = _soft_driver(Evaluate, "cpu", term)

    def evaluate(distance, groups, charges=(1, -1)):
        frame = _frame([(0, 0, 0), (distance, 0, 0)], [0, 0], charges)
        frame["atoms"].insert("group_mask", np.array(groups, dtype=np.uint64))
        sim.run(frame)
        assert frame.meta["energy"] == 0
        for axis in "xyz":
            np.testing.assert_array_equal(frame["atoms"]["f" + axis], 0)
        return term.dU_dlambda()

    # At contact S=1/2, so the derivative at zero is the shifted V(S).
    expected = 8 - _lj(3, 1, 1) if style is LJSoft else 1 / 3 - 2 ** (1 / 6)
    assert evaluate(0, [1, 2]) == pytest.approx(expected, rel=1e-8, abs=0)
    assert evaluate(3, [1, 2]) == 0
    if style is CoulSoft:
        assert evaluate(0, [1, 1], (1, 0)) == 0
    with pytest.raises(RuntimeError, match="singular"):
        evaluate(0, [1, 1])
    term.set_lambda(1)
    with pytest.raises(RuntimeError, match="singular"):
        evaluate(0, [1, 2])
