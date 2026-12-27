"""Emit anisotropic Minimize results in the cell replay's atom order."""

import argparse
import json
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np
from atomiverse.potentials.bond import Harmonic

deck = Path(__file__).parents[3] / "tools/openmm_oracle/inputs/cell_relax.json"
initial = next(row for row in json.loads(deck.read_text()) if row["case"] == "initial")


def replay(name, budget, *, device, check_z=False):
    masked = name.startswith("masked")
    style = "lj" if name == "reduced" else "metal"
    conversion = 1 if style == "lj" else 1602176.634
    if masked:
        xyz = np.array(
            [[1, 1, 1], [3, 1, 1], [5, 5, 5], [5, 7, 5], [9, 9, 9], [9, 9, 11]],
            dtype=float,
        )
        rest = [2.25, 1.75, 2.5]
        target, gain, cap = 0, 512, 0.125
    else:
        xyz = np.array(initial["xyz_A"], dtype=float)
        rest = [initial["r0_A"]]
        target, gain, cap = conversion / 4096, 12, 0.05

    frame = molpy.Frame()
    frame.meta["units_style"] = style
    frame.box = molpy.Box.cube(16)
    atoms = molpy.Block()
    for axis, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, column.copy())
    atoms.insert("mass", np.full(len(xyz), 12.0))
    atoms.insert("atomic_number", np.full(len(xyz), 6, dtype=np.uint32))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    kinds = np.arange(len(rest), dtype=np.uint32)
    bonds.insert("atomi", 2 * kinds)
    bonds.insert("atomj", 2 * kinds + 1)
    bonds.insert("type_id", kinds)
    frame["bonds"] = bonds

    opt = av.Minimize(device=device, units=style)
    opt.set_optimizer(
        av.AnisotropicCellRelax(
            P_target=target, alpha0=gain, max_scale=cap, relax_z=False
        )
    )
    opt.add_criterion(
        av.StressConverged(sigma_target=target, stol=1e-12, check_z=check_z)
    )
    opt.set_evaluator(Harmonic([initial["K_eV_A2"]] * len(rest), rest))
    result = opt.run(frame, budget)
    virial = np.asarray(frame.meta["stress"])
    stress = virial * conversion / frame.box.volume()
    residual = max(abs(stress[: 3 if check_z else 2] - target))
    rows = np.column_stack(
        [frame["atoms"][key] for key in ("x", "y", "z", "fx", "fy", "fz")]
    )
    return (
        name,
        result.iterations,
        int(result.converged),
        result.stop_reason or "-",
        frame.meta["energy"],
        stress[:3].mean(),
        residual,
        *frame.box.lengths,
        *rows.ravel(),
        *virial,
        *stress,
    )


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
args = parser.parse_args()
cases = [("aniso", 1), ("reduced", 1)]
cases.extend((f"masked-{n}", n) for n in (0, 1, 8, 31, 32, 33, 64, 65, 2**40))
cases.append(("masked-control", 1))
for case, limit in cases:
    check_z = case == "masked-control"
    row = replay(case, limit, device=args.device, check_z=check_z)
    print(*row, flush=True)
    if args.device == "cuda":
        cpu = replay(case, limit, device="cpu", check_z=check_z)
        if row[:4] != cpu[:4]:
            raise ValueError(f"{case}: CUDA and CPU termination differ")
        np.testing.assert_allclose(row[4:], cpu[4:], rtol=1e-9, atol=0, err_msg=case)
