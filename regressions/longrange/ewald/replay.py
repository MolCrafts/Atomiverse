"""Compare periodic direct Ewald on the public Evaluate path to raw LAMMPS pins."""

import argparse
import json
import math
from pathlib import Path

import molpy
import numpy as np
from atomiverse.driver import Evaluate
from atomiverse.longrange import CoulLong, KSpaceEwald
from atomiverse.neighbor import NeighborList


def evaluate(row, accuracy, device):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box(molpy.core.Cell.matrix(row["cell"]))
    atoms = molpy.Block()
    tags = np.arange(1, len(row["q"]) + 1, dtype=np.int32)
    atoms.insert("tag", tags)
    atoms.insert("mass", np.ones(len(tags)))
    atoms.insert("type_id", np.zeros(len(tags), dtype=np.uint64))
    atoms.insert("charge", np.asarray(row["q"], dtype=float))
    for name, data in zip("xyz", zip(*row["sites"])):
        atoms.insert(name, np.asarray(data, dtype=float))
    frame["atoms"] = atoms
    sim = Evaluate(device=device, units="lj")
    sim.set_neighbor(NeighborList(row["cutoff"], 0.3))
    sim.set_evaluator(CoulLong(row["alpha"], row["cutoff"]))
    sim.set_evaluator(KSpaceEwald(row["alpha"], accuracy))
    sim.run(frame)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(atoms["tag"][order], tags)
    forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])
    return np.r_[frame.meta["energy"], forces[order].ravel(), frame.meta["stress"]]


def check(rows, cuda=False):
    strains = {(r["axis"], r["strain"]): r["pe"] for r in rows if r["strain"]}
    cases = {
        (bool(r["cell"][0][1]), sum(r["q"]), r["cutoff"], r["k"], r["bits"]): r
        for r in rows
        if not r["strain"]
    }
    if len(cases) != 24 or len(strains) != 12:
        raise ValueError("Incomplete Ewald pins")
    results = {}
    for (skew, charge, cutoff, k, bits), r in sorted(cases.items()):
        if bits != 16:
            continue
        if not skew and r["modes"] != {19: 14335, 22: 22236}[k]:
            raise ValueError("Unexpected cubic mode count")
        accuracy = math.exp(-1.00001 * (math.pi * k / (12 * r["alpha"])) ** 2)
        bg = -math.pi * charge**2 / (2 * r["alpha"] ** 2 * r["vol"])
        raw = np.array(r["total"])
        adjusted = raw + np.array([bg] * 3 + [0] * 3)
        ref = np.r_[r["pe"], r["forces"], adjusted]
        cpu = evaluate(r, accuracy, "cpu")
        key = skew, charge, cutoff
        for device in ("cpu", "cuda") if cuda else ("cpu",):
            actual = cpu if device == "cpu" else evaluate(r, accuracy, device)
            if actual.shape != ref.shape or not np.isfinite([actual, ref]).all():
                raise ValueError(f"{device}: incomplete or nonfinite Ewald result")
            errors = np.abs((actual - ref) / ref)
            report = dict(
                version=r["version"],
                device=device,
                skew=skew,
                Q=charge,
                cutoff=cutoff,
                k=k,
                modes=r["modes"],
                accuracy=accuracy,
                raw=raw.tolist(),
                adjusted=adjusted.tolist(),
                max_relative=errors.max(),
                energy=errors[0],
                force=errors[1:-6].max(),
                virial=errors[-6:].max(),
            )
            if device == "cuda":
                report["max_relative_cpu"] = np.max(np.abs((actual - cpu) / cpu))
            print(json.dumps(report), flush=True)
            np.testing.assert_allclose(actual, ref, rtol=1e-8, atol=0)
            if device == "cuda":
                np.testing.assert_allclose(actual, cpu, rtol=1e-9, atol=0)
            if k == 19:
                results[device, key] = actual
            else:
                np.testing.assert_allclose(
                    results[device, key], actual, rtol=1e-10, atol=0
                )
        if k == 19:
            continue
        smaller = cases[skew, charge, cutoff, 19, bits]
        np.testing.assert_allclose(
            np.r_[smaller["pe"], smaller["forces"], smaller["total"]],
            np.r_[r["pe"], r["forces"], raw],
            rtol=1e-10,
            atol=0,
        )
        if cutoff == 4:
            coarse = cases[skew, charge, cutoff, k, 12]
            np.testing.assert_allclose(
                [r["ecoul"], *r["realpart"]],
                [coarse["ecoul"], *coarse["realpart"]],
                rtol=1e-10,
                atol=0,
            )
            print(
                "table 0 minus table 16 ecoul",
                cases[skew, charge, cutoff, k, 0]["ecoul"] - r["ecoul"],
            )
        elif charge and not skew:
            h = 5e-5
            for axis in range(3):
                derivative = sum(
                    c * strains[axis, i * h]
                    for i, c in [(-2, -1), (-1, 8), (1, -8), (2, 1)]
                ) / (12 * h)
                print("strain", axis, derivative, "minus raw", derivative - raw[axis])
                np.testing.assert_allclose(
                    derivative, adjusted[axis], rtol=1e-8, atol=0
                )
                if math.isclose(derivative, raw[axis], rel_tol=1e-8):
                    raise AssertionError("Missing background was undetected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cuda",
        action="store_true",
        help="also check FP64 CUDA against CPU and LAMMPS",
    )
    pins = Path(__file__).with_name("lammps-20250722.jsonl")
    check(
        [json.loads(line) for line in pins.read_text().splitlines()],
        cuda=parser.parse_args().cuda,
    )
