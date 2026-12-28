"""Replay shuffled periodic waters through the public local Evaluate API."""

import json
import math
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np
from atomiverse import longrange


def evaluate(row, part):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box(
        molpy.core.Cell.matrix([[16, 0, 0], [0, 16, 1.25], [0, 0, 16]])
    )
    atoms = molpy.Block()
    order = np.array([5, 1, 3, 6, 4, 2], dtype=np.int32)
    atoms.insert("tag", order)
    oxygen = order % 3 == 1
    atoms.insert("type_id", np.where(oxygen, 1, 2).astype(np.uint64))
    atoms.insert("mass", np.where(oxygen, 15.9994, 1.008))
    atoms.insert("charge", np.where(oxygen, -1.04, 0.52))
    data = (
        Path(__file__).resolve().parents[3]
        / "tools/lammps_oracle/inputs/tip4p_cut/data.water"
    )
    xyz = np.loadtxt(
        data,
        skiprows=next(
            i
            for i, line in enumerate(data.read_text().splitlines(), 1)
            if line.startswith("Atoms")
        )
        + 1,
        max_rows=6,
        usecols=(4, 5, 6),
    )
    for axis, col in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, col.copy())
    frame["atoms"] = atoms
    bonds = molpy.Block()
    for key, values in zip(
        ("atomi", "atomj", "type_id"),
        ([1, 1, 4, 4], [5, 2, 0, 3], [0] * 4),
        strict=True,
    ):
        bonds.insert(key, np.array(values, dtype=np.uint64))
    frame["bonds"] = bonds
    weights = (0, row["s13"], 0)
    pair = av.PairLJCutTip4pLong(
        1,
        2,
        0.15,
        0.9572,
        math.radians(104.52),
        row["epsilon"],
        3.15365,
        5,
        6,
        0.4,
        True,
        weights,
        weights,
        isolated=part != "full",
    )
    driver = av.Evaluate(device="cpu", units="lj")
    driver.set_neighbor(av.NeighborList(pair.neighbor_cutoff(), 0.1))
    if part != "mesh":
        driver.set_evaluator(pair)
    if part != "real":
        driver.set_evaluator(longrange.KSpacePPPMTip4p(pair, [row["mesh"]] * 3))
    driver.run(frame)
    if part != "mesh":
        np.testing.assert_allclose(
            [pair.lj_energy, pair.coul_energy],
            [row["evdwl"], row["ecoul"]],
            rtol=1e-8,
            atol=0,
        )
    out = frame["atoms"]
    force = np.column_stack([out[key] for key in ("fx", "fy", "fz")])[
        np.argsort(out["tag"])
    ]
    return np.r_[frame.meta["energy"], force.flatten(), frame.meta["stress"]]


if __name__ == "__main__":
    records = list(
        map(
            json.loads,
            Path(__file__).with_name("tip4p-long.jsonl").read_text().splitlines(),
        )
    )
    worst = 0
    for full, real in zip(records[::2], records[1::2], strict=True):
        for part, row in (("real", real), ("mesh", full), ("full", full)):
            expected = np.r_[row["pe"], row["forces"], row["pv"]]
            if part == "mesh":
                expected = np.r_[
                    full["elong"],
                    np.subtract(full["forces"], real["forces"]),
                    full["pk"],
                ]
            actual = evaluate(row, part)
            errors = np.abs((actual - expected) / expected)
            print(
                json.dumps(
                    {
                        "mesh": row["mesh"],
                        "s13": row["s13"],
                        "part": part,
                        "energy": actual[0],
                        "force": actual[1:19].tolist(),
                        "virial": actual[19:].tolist(),
                        "errors": [
                            float(errors[0]),
                            float(max(errors[1:19])),
                            float(max(errors[19:])),
                        ],
                    }
                ),
                flush=True,
            )
            worst = (
                max(worst, float(np.max(errors)))
                if np.all(np.isfinite(errors))
                else math.inf
            )
    if worst > 1e-8:
        raise SystemExit(f"max relative error {worst}")
