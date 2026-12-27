"""Replay both angular settings twice through public CPU Evaluate."""

import json
import os
from pathlib import Path

# Keep native progress messages out of the JSON Lines stream by default.
if __name__ == "__main__":
    os.environ.setdefault("ATV_LOG_LEVEL", "warn")

import atomiverse as av
import molpy
import numpy as np

HERE = Path(__file__).resolve().parent
DECK = HERE.parents[2] / "tools/lammps_oracle/inputs/sw/cases"


def check(label, values, expected):
    if values.shape != expected.shape or not np.isfinite([values, expected]).all():
        raise ValueError(f"{label}: invalid observable array")
    limit = np.where(abs(expected) <= 1e-12, 1e-11, 1e-8 * abs(expected))
    error = abs(values - expected)
    if np.any(error > limit):
        i = np.argmax(error / limit)
        raise AssertionError(
            f"{label}[{i}]: {values[i]} vs {expected[i]}, limit {limit[i]}"
        )


def main():
    pins = {}
    for line in (HERE / "lammps-20250722.jsonl").read_text().splitlines():
        pin = json.loads(line)
        key = pin["case"], pin["threebody"]
        if key in pins or pin["version"] != 20250722:
            raise ValueError(f"Duplicate or wrong version for {key}")
        pins[key] = pin
    if len(pins) != 22:
        raise ValueError("Expected 22 SW records")

    rows = iter(DECK.read_text().splitlines())
    for header in rows:
        case, names, *box, count = header.split()
        n = int(count)
        mapping = names.split(",")
        name = "Si" if names == "Si" else "GaN"
        numbers = np.array(
            [{"Ga": 31, "N": 7, "Si": 14}[s] for s in mapping], dtype=np.uint64
        )
        data = np.array([next(rows).split() for _ in range(n)], dtype=float)
        tags = np.roll(np.arange(n, dtype=np.int32), 1)
        types = data[tags, 0].astype(np.uint64) - 1
        cell = list(map(float, box))
        results = {}
        for mode in ("on", "off"):
            pin = pins.pop((case, mode))
            if pin["mapping"] != mapping or pin["potential"] != name + ".sw":
                raise ValueError(f"{case}: mismatched SW parameters")
            expected = np.array(pin["values"])
            frame = molpy.Frame()
            frame.box = molpy.Box.from_lengths_tilts(cell[:3], cell[3:])
            frame.meta["units_style"] = "metal"
            atoms = molpy.Block()
            atoms.insert("tag", tags.copy())
            atoms.insert("type_id", types.copy())
            atoms.insert("atomic_number", numbers[types])
            for i, key in enumerate("xyz", 1):
                atoms.insert(key, data[tags, i])
            frame["atoms"] = atoms
            sw = av.StillingerWeber(name, threebody=mode == "on")
            driver = av.Evaluate(device="cpu", units="metal")
            driver.set_neighbor(av.NeighborList(sw.neighbor_cutoff, 0.3)).set_evaluator(
                sw
            )
            for repeat in range(2):
                driver.run(frame)
                atoms = frame["atoms"]
                returned = np.asarray(atoms["tag"])
                order = np.argsort(returned)
                np.testing.assert_array_equal(returned[order], np.arange(n))
                forces = np.column_stack([atoms[k] for k in ("fx", "fy", "fz")])
                values = np.r_[
                    frame.meta["energy"], forces[order].ravel(), frame.meta["stress"]
                ]
                check((case, mode, repeat), values, expected)
                if mode == "on":
                    results[repeat] = values, expected
                else:
                    full, reference = results[repeat]
                    check(
                        (case, "angular", repeat), full - values, reference - expected
                    )
                print(
                    json.dumps(
                        dict(
                            case=case,
                            threebody=mode,
                            repeat=repeat,
                            lammps=pin["version"],
                            values=values.tolist(),
                        )
                    ),
                    flush=True,
                )
    if pins:
        raise ValueError(f"Unexpected SW records: {list(pins)}")


if __name__ == "__main__":
    main()
