"""Replay the isolated D4 pins through the public Python API."""

import json
from pathlib import Path

import molpy
import molpy.io
import numpy as np

from atomiverse.scf import D4


def replay():
    archive = Path(__file__).resolve()
    inputs = archive.parents[3] / "tools/dftd4_oracle/inputs/molecular"
    records = [
        json.loads(line)
        for line in archive.with_suffix(".jsonl").read_text().splitlines()
    ]
    pins = {(r["xyz"], r["s9"]): r for r in records}
    decks = ("water.xyz", "cluster.xyz", "ammonium.xyz")
    if len(records) != 6 or pins.keys() != {
        (name, s) for name in decks for s in (0, 1)
    }:
        raise ValueError("Expected exactly one pair and one ATM pin per molecule")

    for name in decks:
        path = inputs / name
        charge = int(path.read_text().splitlines()[1].removeprefix("charge="))
        frame = molpy.io.read_xyz(path)
        frame.meta["units_style"] = "electronic"
        molpy.Element.fill_atomic_numbers(frame)
        errors = []
        for s9 in (0, 1):
            pin = pins[name, s9]
            if pin["charge"] != charge or pin["dftd4"] != "4.3.1":
                raise ValueError(f"Inconsistent pin for {name}, s9={s9}")
            method = D4(charge=charge, s9=s9)
            energy = method.energy(frame)
            forces = method.forces(frame)
            gradient = np.asarray(pin["gradient_Ha_per_Bohr"]).reshape(-1, 3)
            if forces.shape != gradient.shape:
                raise ValueError(f"Incorrect force shape for {name}")
            errors.append((energy - pin["energy_Ha"], forces + gradient))
            print(
                json.dumps(
                    dict(
                        xyz=name,
                        s9=s9,
                        dftd4=pin["dftd4"],
                        energy_Ha=energy,
                        forces_Ha_per_Bohr=forces.tolist(),
                    ),
                    allow_nan=False,
                )
            )

        errors.append((errors[1][0] - errors[0][0], errors[1][1] - errors[0][1]))
        for label, (de, df) in zip(("pair", "ATM", "difference"), errors):
            if not (abs(de) <= 1e-6 and np.all(np.abs(df) <= 1e-7)):
                raise AssertionError(
                    f"{name} {label}: ΔE={de} Ha, max |ΔF|={np.max(np.abs(df))} Ha/Bohr"
                )


if __name__ == "__main__":
    replay()
