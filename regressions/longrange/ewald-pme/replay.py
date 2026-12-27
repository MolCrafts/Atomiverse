"""Replay combined real and smooth mesh electrostatics through public drivers."""

import argparse
import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse import Evaluate
from atomiverse.longrange import CoulLong, KSpacePME
from atomiverse.md import MD
from atomiverse.md.barostat import BerendsenBarostat
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList


def replay(case, driver, spacing, order, device="cpu"):
    f = molpy.Frame()
    f.meta["units_style"] = "lj"
    f.box = molpy.Box.from_lengths_tilts(case["lengths"], case["tilts"])
    atoms = molpy.Block()
    tags = np.arange(1, len(case["charges"]) + 1, dtype=np.int32)
    atoms.insert("tag", tags.copy())
    atoms.insert("mass", np.ones(len(tags)))
    atoms.insert("type_id", np.zeros(len(tags), dtype=np.uint64))
    atoms.insert("charge", np.array(case["charges"], dtype=float))
    for axis, col in zip("xyz", zip(*case["xyz"]), strict=True):
        atoms.insert(axis, np.array(col, dtype=float))
        atoms.insert("v" + axis, np.zeros(len(tags)))
    f["atoms"] = atoms
    alpha, rc = case["alpha"], case["cutoff"]
    sim = driver(device=device, units="lj")
    sim.set_neighbor(NeighborList(rc, 0.5))
    sim.set_evaluator(CoulLong(alpha, rc, 1, 1, 1))
    sim.set_evaluator(KSpacePME(alpha, spacing, order))
    if driver is MD:
        sim.set_integrator(VelocityVerlet(0.001))
        # Request the virial without taking a barostat step.
        sim.set_barostat(BerendsenBarostat(0, 1, 0.001))
        sim.run(f, 0)
    else:
        sim.run(f)
    atoms = f["atoms"]
    rows = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(np.asarray(atoms["tag"])[rows], tags)
    xyz = np.column_stack([atoms[k] for k in "xyz"])[rows]
    np.testing.assert_allclose(xyz, case["xyz"], atol=1e-14, rtol=0)
    force = np.column_stack([atoms["f" + k] for k in "xyz"])[rows]
    return np.array([f.meta["energy"], *force.ravel(), *f.meta["stress"]])


def errors(actual, ref, name):
    if actual.shape != ref.shape or not np.isfinite([actual, ref]).all():
        raise ValueError(f"{name}: incomplete or nonfinite result")
    zero = ref == 0
    np.testing.assert_allclose(
        actual[zero], 0, rtol=0, atol=0 if name == "dimer" else 1e-12
    )
    return np.abs(actual - ref) / np.where(zero, 1, np.abs(ref))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cuda",
        action="store_true",
        help="also check FP64 CUDA against LAMMPS and CPU",
    )
    args = parser.parse_args()
    with Path(__file__).with_name("lammps-20250722.jsonl").open() as stream:
        pins = {
            (row["case"], tuple(row["kmax"])): row for row in map(json.loads, stream)
        }
    for name in ("ortho", "tilted", "dimer"):
        previous = None
        for m in (8, 12, 16):
            case = pins[name, (m,) * 3]
            ref = np.array([case["energy"][-1], *case["force"], *case["virial"]])
            if previous is not None:
                delta = errors(previous, ref, name).max()
                print(json.dumps(dict(case=name, kmax=m, change=delta)))
            previous = ref
        if delta > 1e-12:
            raise ValueError(f"{name}: unconverged Ewald")
        for driver in (Evaluate, MD):
            for spacing, order in ((0.75, 6), (0.25, 10), (0.18, 12)):
                cpu = replay(case, driver, spacing, order)
                comparisons = {"cpu": errors(cpu, ref, name)}
                if args.cuda:
                    cuda = replay(case, driver, spacing, order, device="cuda")
                    comparisons["cuda"] = errors(cuda, ref, name)
                    comparisons["cuda_vs_cpu"] = errors(cuda, cpu, name)

                for label, err in comparisons.items():
                    row = dict(
                        case=name,
                        driver=driver.__name__,
                        spacing=spacing,
                        order=order,
                        energy=err[0],
                        force=err[1:-6].max(),
                        virial=err[-6:].max(),
                    )
                    if args.cuda:
                        row["comparison"] = label
                    print(json.dumps(row))
                    parity = label == "cuda_vs_cpu"
                    if spacing == 0.75 and not parity:
                        if err.max() <= 1e-8:
                            raise ValueError(
                                f"{label}: coarse control unexpectedly passed"
                            )
                    elif err.max() > (1e-9 if parity else 1e-8):
                        raise ValueError(
                            f"{name} {label}: component {err.argmax()} missed tolerance"
                        )
