"""Emit the public CPU Minimize results in check.py's tag-ordered format."""

import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse.minimizer import (
    AnisotropicCellRelax,
    ForceConverged,
    IsotropicCellRelax,
    JointIsotropicRelax,
    Minimize,
    PressureConverged,
    StressConverged,
)
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.bond import Harmonic
from atomiverse.potentials.pair import LJCut

root = Path(__file__).resolve().parents[3]
deck = json.loads((root / "tools/openmm_oracle/inputs/cell_relax.json").read_text())
cases = {row["case"]: row for row in deck}
initial = cases["initial"]
wide = 1 << 40


def replay(name, budget):
    combined = name == "combined"
    units = "lj" if combined or name == "reduced" else "metal"
    conversion = 1 if units == "lj" else 1602176.634
    start = np.array([[1, 1, 1], [3, 1, 1]] if combined else initial["xyz_A"], float)
    frame = molpy.Frame()
    frame.meta["units_style"] = units
    frame.box = molpy.Box.cube(initial["box_A"][0])
    atoms = molpy.Block()
    for axis, column in zip("xyz", start.T, strict=True):
        atoms.insert(axis, column.copy())
    atoms.insert("tag", np.array([1, 2], dtype=np.int32))
    atoms.insert("type_id", np.zeros(2, dtype=np.uint32))
    atoms.insert("mass", np.full(2, 12.0))
    frame["atoms"] = atoms

    opt = Minimize(device="cpu", units=units)
    if name in ("lj", "outside", "inside"):
        pair = cases[name]
        cutoff = pair["cutoff_A"]
        opt.set_evaluator(
            LJCut(pair["epsilon_eV"], pair["sigma_A"], cutoff, energy_shift=False)
        )
        opt.set_neighbor(NeighborList(cutoff, 0.3))
    else:
        bonds = molpy.Block()
        for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
            bonds.insert(key, np.array([value], dtype=np.uint32))
        frame["bonds"] = bonds
        rest = {"zero": 3, "minimum": 3.375, "combined": 2.53125}.get(
            name, initial["r0_A"]
        )
        opt.set_evaluator(Harmonic([initial["K_eV_A2"]], [rest]))

    masked = name in ("aniso", "reduced")
    joint = name in ("joint", "zero", "uphill", "combined")
    target = 0
    if masked:
        target = conversion / 4096
        opt.set_optimizer(AnisotropicCellRelax(target, alpha0=12, relax_z=False))
        opt.add_criterion(StressConverged(target, stol=1e-12, check_z=False))
    elif joint:
        step, gain = {"combined": (0.125, 384), "uphill": (1.25, 0)}.get(
            name, (0.15, 256)
        )
        opt.set_optimizer(
            JointIsotropicRelax(atom_step=step, alpha0=gain, max_scale=0.125)
        )
    else:
        if name in ("lj", "outside", "two", "four"):
            target = -1e6
        elif name == "inside":
            target = 1e6
        gain = 256 if name in ("initial", "iso") else 512
        opt.set_optimizer(
            IsotropicCellRelax(
                target, alpha0=gain, max_scale=0.25 if name == "inside" else 0.125
            )
        )
    # The original binary-exact step uses Minimize's default force criterion.
    if not masked and not combined:
        opt.add_criterion(PressureConverged(P_target=target, ptol=1e-12))
        if joint:
            opt.add_criterion(ForceConverged())

    result = opt.run(frame, budget)
    matrix = np.asarray(frame.box.matrix)
    box = matrix.diagonal()
    np.testing.assert_array_equal(matrix, np.diag(box))
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(np.asarray(atoms["tag"])[order], [1, 2])
    rows = np.column_stack([atoms[key] for key in ("x", "y", "z", "fx", "fy", "fz")])[
        order
    ]
    xyz = rows[:, :3]
    energy = frame.meta["energy"]
    virial = np.asarray(frame.meta["stress"])
    diagonal = conversion * virial[:3] / frame.box.volume()
    pressure = diagonal.mean()
    residual = max(abs(diagonal[:2] - target)) if masked else abs(pressure - target)
    if combined:
        assert result.iterations == 1 and not result.converged
        np.testing.assert_array_equal(box, [18] * 3)
        np.testing.assert_array_equal(
            xyz, [[0.984375, 1.125, 1.125], [3.515625, 1.125, 1.125]]
        )
        assert np.linalg.norm(xyz[1] - xyz[0]) == 2.53125
        np.testing.assert_array_equal(rows[:, 3:], np.zeros((2, 3)))
        np.testing.assert_array_equal(virial, np.zeros(6))
        assert energy == pressure == residual == 0
        return
    if not budget or name == "zero":
        np.testing.assert_array_equal(xyz, start)
        np.testing.assert_array_equal(box, initial["box_A"])
    if name in ("zero", "minimum"):
        terminal = 2 if name == "zero" else 1
        assert result.iterations == min(budget, terminal)
        assert result.converged == (budget >= terminal)
        if budget != wide:
            return
    if not budget:
        pressure = residual = 0
    print(
        name,
        result.iterations,
        int(result.converged),
        energy,
        pressure,
        residual,
        *box,
        *rows.flat,
        *virial,
    )


def masked_equilibrium(budget):
    # One axial spring per direction. The constrained z spring stays compressed.
    start = np.repeat([1.0, 5.0, 9.0], 2)[:, None] * np.ones(3)
    start[1::2] += 2 * np.eye(3)
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(16)
    atoms = molpy.Block()
    for axis, column in zip("xyz", start.T, strict=True):
        atoms.insert(axis, column.copy())
    atoms.insert("mass", np.full(6, 12.0))
    atoms.insert("tag", np.arange(1, 7, dtype=np.int32))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    kinds = np.arange(3, dtype=np.uint32)
    bonds.insert("atomi", 2 * kinds)
    bonds.insert("atomj", 2 * kinds + 1)
    bonds.insert("type_id", kinds)
    frame["bonds"] = bonds
    opt = Minimize(device="cpu", units="metal")
    opt.set_optimizer(AnisotropicCellRelax(alpha0=512, max_scale=0.125, relax_z=False))
    opt.set_evaluator(Harmonic([2] * 3, [2.25, 1.75, 2.5]))
    opt.add_criterion(StressConverged(stol=1e-12, check_z=False))
    result = opt.run(frame, budget)
    assert result.iterations == min(1, budget) and result.converged == bool(budget)
    edges = np.array([18, 14, 16] if budget else [16] * 3)
    np.testing.assert_array_equal(frame.box.matrix, np.diag(edges))
    xyz = np.column_stack([frame["atoms"][axis] for axis in "xyz"])
    np.testing.assert_array_equal(xyz, start * (edges / 16))
    if budget:
        assert frame.meta["energy"] == 0.5
        np.testing.assert_array_equal(frame.meta["stress"], [0, 0, 4, 0, 0, 0])


for limit in (0, 1, 8, 31, 32, 33, 64, 65, wide):
    masked_equilibrium(limit)
    replay("zero", limit)
    replay("minimum", limit)
for case in ("initial", "lj"):
    replay(case, 0)
for case in (
    "iso",
    "aniso",
    "reduced",
    "joint",
    "uphill",
    "outside",
    "inside",
    "combined",
):
    replay(case, 1)
replay("two", 2)
replay("four", 4)
