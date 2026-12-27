"""Replay balanced UHF and the polarized O2 control through public Python."""

import argparse
import json
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np


def replay(pin, forces, cuda):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    for axis, values in zip(
        "xyz", zip(*pin["positions_angstrom"], strict=True), strict=True
    ):
        atoms.insert(axis, np.array(values, dtype=float))
    atoms.insert("atomic_number", np.array(pin["atomic_numbers"], dtype=np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(20.0)
    cls = av.CudaUHF if cuda else av.UHF
    method = cls("STO-3G", *pin["nelec"], pin["charge"], tol=1e-12, max_iter=200)
    method.conv_tol_grad = 1e-8
    if not cuda:
        method.init_guess = "hcore" if pin["name"].endswith("-Hcore") else "minao"
        method.damping = 0.0
        method.diis_space = 8
        method.diis_start_cycle = 1
    errors = {}
    if forces:
        gradient = -np.asarray(method.forces(frame)) / (
            27.211386245988 * 1.8897261245650618
        )
        expected = np.asarray(pin["gradient_ha_bohr"])
        if gradient.shape != expected.shape:
            raise ValueError(f"{pin['name']}: wrong gradient shape {gradient.shape}")
        errors["gradient"] = float(np.max(np.abs(gradient - expected)))
        errors["net"] = float(np.max(np.abs(gradient.sum(axis=0))))
    else:
        method.run(frame)
    if not method.converged() or not 1 < method.iterations() <= method.max_iter:
        raise RuntimeError(f"{pin['name']}: invalid convergence")
    errors["energy"] = abs(method.energy() - pin["energy_ha"])
    errors["spin"] = abs(method.spin_square() - pin["spin_square"])
    limits = {"energy": 1e-8, "gradient": 1e-6, "net": 1e-8, "spin": 1e-9}
    if any(not value < limits[key] for key, value in errors.items()):
        raise ValueError(f"{pin['name']}: {errors}")
    print(
        json.dumps(
            {
                "name": pin["name"],
                "backend": "cuda" if cuda else "cpu",
                "pyscf": pin["version"],
                "forces": forces,
                "iterations": method.iterations(),
                "errors": errors,
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="Replay the MINAO cases on CUDA")
    args = parser.parse_args()
    for line in (
        Path(__file__).with_name("minao-pyscf-2.15.1.jsonl").read_text().splitlines()
    ):
        case = json.loads(line)
        if args.cuda and case["name"].endswith("-Hcore"):
            continue
        replay(case, False, args.cuda)
        replay(case, True, args.cuda)
