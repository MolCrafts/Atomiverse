"""Pair evaluator parameters checked against closed-form energies."""

from __future__ import annotations

import math
import os

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD", "ATV_BUILD_POTENTIALS")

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
    frame = _frame(
        [(i, i, -0.5 * i) for i in range(4)], [0] * 4, q, bonds=[(0, 1), (1, 2), (2, 3)]
    )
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
    assert energy == pytest.approx(expected, rel=1e-12)
    # W = U n ⊗ n with unit direction (2, 2, -1) / 3.
    virial = expected * np.array([4, 4, 1, 4, -2, -2]) / 9
    np.testing.assert_allclose(frame.meta["stress"], virial, rtol=1e-12, atol=0)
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
                [(i, 0, 0) for i in range(4)], [0] * 4,
                [charge, -charge, charge, -charge], [(0, 1), (1, 2), (2, 3)],
            )
            if driver is MD:
                sim.run(frame, 0)
            else:
                sim.run(frame)
            energies.append(float(frame.meta["energy"]))
            virials.append(np.asarray(frame.meta["stress"], dtype=np.float64))
    # Only the bare x-directed correction changes between the two runs.
    for i, delta in enumerate((2.75, 2.75 / 4)):
        assert energies[i + 2] - energies[i] == pytest.approx(delta, rel=1e-12)
        np.testing.assert_allclose(
            virials[i + 2] - virials[i], [delta, 0, 0, 0, 0, 0], rtol=1e-12, atol=1e-12
        )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("driver", [MD, Evaluate])
@pytest.mark.parametrize(
    ("terms", "expected"),
    [
        ((LJCut(1, 0.75, 3, energy_shift=False),), _lj(1, 1, 0.75)),
        ((LJCut([LJTypeCoeff(0, 0, 1, 0.75)], 3, energy_shift=False),), _lj(1, 1, 0.75)),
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
    energy = _radial_energy(device, driver, frame, *terms)
    assert energy == pytest.approx(expected, rel=1e-9)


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
    with pytest.raises(RuntimeError, match="charge"):
        if driver is MD:
            sim.run(frame, 0)
        else:
            sim.run(frame)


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
    tail = sum(
        8 * math.pi * eps * sig**6 * (sig**6 - 3 * rc**6) / (9 * rc**9)
        for eps, sig, rc in [*diagonal, cross, cross]
    ) / 40**3
    eps, sig, rc = cross
    offset = 0 if shift is False else _lj(rc, eps, sig)
    expected = 0.5 * (_lj(1.25, eps, sig) - offset) + tail
    assert energy == pytest.approx(expected, rel=1e-9)

    # The offset and tail are position independent. Only the tail contributes
    # to the diagonal virial, in addition to the half-weighted pair.
    sr6 = (sig / 1.25) ** 6
    virial = 12 * eps * sr6 * (2 * sr6 - 1)
    force = virial / 1.25
    forces = np.column_stack([np.asarray(frame["atoms"][k]) for k in ("fx", "fy", "fz")])
    np.testing.assert_allclose(forces, [[-force, 0, 0], [force, 0, 0]], rtol=1e-9, atol=1e-12)
    pressure_tail = sum(
        16 * math.pi * e * s**6 * (2 * s**6 - 3 * r**6) / (9 * r**9)
        for e, s, r in [*diagonal, cross, cross]
    ) / 40**3
    assert frame.meta["stress"] == pytest.approx(
        [virial + pressure_tail, pressure_tail, pressure_tail, 0, 0, 0], rel=1e-9, abs=1e-12
    )
