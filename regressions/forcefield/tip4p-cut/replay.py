"""Replay the shuffled water dimers through public Python Evaluate."""

import argparse
import json
import math
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np

HERE = Path(__file__).resolve().parent
INPUT = HERE.parents[2] / "tools/lammps_oracle/inputs/tip4p_cut"
CASES = {"periodic", "fractional", "onsite", "lj", "coul", "inside", "outside"}


def evaluate(device, shift, d, lj, coul, eps, qo, qh, s12, s13):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box(
        molpy.core.Cell.matrix([[16, 0, 0], [0, 16, 1.25], [0, 0, 16]])
    )
    data = (INPUT / "data.water").read_text()
    atom_table, topology = data.split("Atoms # full")[1].split("Bonds")
    bonds, angles = topology.split("Angles")
    tag, molecule, kind, _, x, y, z = np.loadtxt(atom_table.splitlines()).T
    rows = np.argsort(tag).astype(np.uint64)
    atoms = molpy.Block()
    atoms.insert("tag", tag.astype(np.int32))
    atoms.insert("type_id", kind.astype(np.uint64))
    atoms.insert("mass", np.where(kind == 1, 15.9994, 1.008))
    atoms.insert("charge", np.where(kind == 1, qo, qh))
    atoms.insert("x", x + shift * (molecule == 2))
    atoms.insert("y", y.copy())
    atoms.insert("z", z.copy())
    frame["atoms"] = atoms

    for name, table in (("bonds", bonds), ("angles", angles)):
        endpoints = np.loadtxt(table.splitlines(), dtype=int)[:, 2:]
        block = molpy.Block()
        for key, tags in zip(("atomi", "atomj", "atomk"), endpoints.T):
            block.insert(key, rows[tags - 1])
        block.insert("type_id", np.zeros(len(endpoints), dtype=np.uint64))
        frame[name] = block

    pair = av.PairLJCutTip4pCut(
        1, 2, d, 0.9572, math.radians(104.52), eps, 3.15365, lj, coul
    )
    pair.set_special_bonds(s12, s13, 0)
    sim = av.Evaluate(device=device, units="lj")
    sim.set_neighbor(av.NeighborList(pair.neighbor_cutoff(), 0.1))
    sim.set_evaluator(pair)
    sim.run(frame)
    atoms = frame["atoms"]
    forces = np.column_stack([atoms[key] for key in ("fx", "fy", "fz")])
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(np.asarray(atoms["tag"])[order], np.arange(1, 7))
    return np.r_[frame.meta["energy"], forces[order].ravel(), frame.meta["stress"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="CUDA also checks FP64 parity against CPU",
    )
    args = parser.parse_args()
    records = [
        json.loads(line) for line in (HERE / "lammps.jsonl").read_text().splitlines()
    ]
    pins = {r["case"]: np.array(r["values"]) for r in records}
    cases = [line.split() for line in (INPUT / "cases").read_text().splitlines()]
    inputs = {name: list(map(float, fields)) for name, *fields in cases}
    if (
        len(records) != len(CASES)
        or len(cases) != len(CASES)
        or pins.keys() != CASES
        or inputs.keys() != CASES
        or any(r["lammps"] != 20250722 for r in records)
    ):
        raise ValueError("Expected seven unique LAMMPS 20250722 cases and inputs")
    baseline = {}
    for device in ("cpu", "cuda") if args.device == "cuda" else ("cpu",):
        for name, params in inputs.items():
            actual = evaluate(device, *params)
            ref = pins[name]
            if (
                actual.shape != (25,)
                or ref.shape != (25,)
                or not np.isfinite([actual, ref]).all()
            ):
                raise ValueError(name)
            np.testing.assert_allclose(actual, ref, atol=0, rtol=1e-8, err_msg=name)
            if device == "cpu":
                baseline[name] = actual
            else:
                np.testing.assert_allclose(
                    actual, baseline[name], atol=0, rtol=1e-9, err_msg=name
                )
            if name == "lj":
                np.testing.assert_array_equal(actual[1:19].reshape(2, 3, 3)[:, 1:], 0)
            print(
                json.dumps(
                    {
                        "device": device,
                        "case": name,
                        "lammps": 20250722,
                        "values": actual.tolist(),
                    }
                )
            )

        control = inputs["periodic"].copy()
        control[1] = 0
        onsite = evaluate(device, *control)
        np.testing.assert_allclose(onsite, pins["onsite"], atol=0, rtol=1e-8)
        if np.allclose(onsite, pins["periodic"], atol=0, rtol=1e-8):
            raise AssertionError(
                "Removing the displacement still passed the periodic pin"
            )
        print(
            json.dumps(
                {
                    "device": device,
                    "control": "d=0",
                    "rejected": "periodic",
                    "matched": "onsite",
                }
            )
        )
