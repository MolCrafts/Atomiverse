"""Replay initial UHF energies against PySCF, or force Hcore as a negative control."""

import argparse
import json
import math
from pathlib import Path

import molpy
import numpy as np
from atomiverse.scf import UHF

PINS = Path(__file__).with_name("minao-second-row-pyscf-2.15.1.jsonl")
BASES = {"6-31g": "6-31G", "def2-tzvppd": "def2-TZVPPD-Cartesian"}


def energy(pin, guess, inspect_seed=False):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    for key, values in zip("xyz", zip(*(xyz for _, xyz in pin["atoms"]))):
        atoms.insert(key, np.array(values, dtype=np.float64))
    atoms.insert("atomic_number", np.array(pin["atomic_numbers"], dtype=np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(40.0)
    method = UHF(
        BASES[pin["basis"]], *pin["nelec"], pin["charge"], tol=1e-12, max_iter=1
    )
    method.init_guess = guess
    method.damping = 0.0
    method.conv_tol_grad = 1e-8
    errors = {}
    if inspect_seed:
        a, b, s = method.initial_density(frame, with_overlap=True)
        n = pin["rank"]
        if any(x.shape != (n, n) for x in (a, b, s)):
            raise ValueError(f"{pin['name']}: incorrect AO dimensions")
        d = np.sqrt(s.diagonal() / np.diag(pin["S"]))
        scale = np.outer(d, d)
        for key, actual in {
            "S": s / scale,
            "seed": np.stack((a, b)) * scale,
            "density": (a + b) * scale,
            "traces": [np.trace(p @ s) for p in (a, b)],
            "trace": np.trace((a + b) @ s),
        }.items():
            error = float(np.max(np.abs(np.asarray(actual) - pin[key])))
            if not math.isfinite(error) or error > 1e-9:
                raise ValueError(f"{pin['name']}: MINAO {key} error {error}")
            errors[key] = error
    method.run(frame)
    if method.iterations() != 1 or not math.isfinite(method.energy()):
        raise ValueError(f"{pin['name']}: invalid first step")
    return method.energy(), errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force-hcore", action="store_true")
    args = parser.parse_args()
    for line in PINS.read_text().splitlines():
        pin = json.loads(line)
        value, errors = energy(pin, "hcore" if args.force_hcore else "minao", True)
        error = abs(value - pin["initial_ha"])
        if error > 1e-9:
            raise ValueError(f"{pin['name']}: MINAO energy error {error} Ha")
        control, _ = energy(pin, "hcore")
        if abs(control - value) <= 1e-9:
            raise ValueError(f"{pin['name']}: indistinguishable Hcore start")
        if pin["spin"] and abs(control - pin["hcore_ha"]) > 1e-9:
            raise ValueError(f"{pin['name']}: polarized Hcore energy mismatch")
        print(
            json.dumps(
                dict(
                    name=pin["name"],
                    pyscf=pin["version"],
                    initial_ha=value,
                    error_ha=error,
                    seed_errors=errors,
                    hcore_ha=control,
                )
            )
        )
