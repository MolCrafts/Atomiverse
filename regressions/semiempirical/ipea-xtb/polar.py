"""Replay the versioned IPEA records through the public single-point entry."""

import argparse
import json
from pathlib import Path

import molpy
import numpy as np

import atomiverse as atv


def compare(pin, device="cpu"):
    rows = [line.split() for line in pin["xyz_angstrom"]]
    numbers = {"H": 1, "C": 6, "N": 7, "O": 8}
    atoms = molpy.Block()
    atoms.insert(
        "atomic_number", np.array([numbers[row[0]] for row in rows], np.uint32)
    )
    for key, values in zip("xyz", np.array([row[1:] for row in rows], float).T):
        atoms.insert(key, values.copy())
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(60.0)
    frame["atoms"] = atoms
    method = atv.IPEA(device=device)
    method.with_forces = True
    if "IP_eV" not in pin:
        method.scc_tol = 1e-13
    else:
        method.compute_vip = method.compute_vea = True
    atv.single_point(frame, method, device=device)
    residual = method.last_scc_residual()
    print(
        "xtb",
        pin["xtb"],
        pin["case"],
        "iterations",
        method.last_scc_iterations(),
        "residual (e)",
        residual,
    )
    if not 0 <= residual < method.scc_tol:
        raise ValueError("unconverged shell populations")
    charges = np.asarray(frame["atoms"]["charge"])
    print("charges (e)", charges, "sum", charges.sum())
    np.testing.assert_allclose(charges.sum(), method.charge, atol=1e-9, rtol=0)
    if "IP_eV" in pin:
        values = [method.last_vip(), method.last_vea()]
        print("VIP, VEA (eV)", values)
        np.testing.assert_allclose(
            values, [pin["IP_eV"], pin["EA_eV"]], atol=0.15, rtol=0
        )
        return
    print("charge errors (e)", charges - pin["charges_e"])
    np.testing.assert_allclose(charges, pin["charges_e"], atol=2e-6, rtol=0)
    forces = np.column_stack([frame["atoms"]["f" + k] for k in "xyz"])
    energy = frame.meta["energy"]
    ref = pin["TOTAL ENERGY_Eh"] * 27.211386245988
    print(
        "energy (eV)",
        energy,
        "error",
        energy - ref,
        "max force error (eV/A)",
        np.max(np.abs(forces - pin["forces_eV_A"])),
    )
    print("signed force errors (eV/A)", forces - pin["forces_eV_A"])
    np.testing.assert_allclose(energy, ref, atol=0.05, rtol=0)
    np.testing.assert_allclose(forces, pin["forces_eV_A"], atol=0.001, rtol=0)
    if pin["case"] == "h2o_pair_ipea_switch":
        # Normal forces isolate the long-range interaction between planar waters.
        np.testing.assert_allclose(
            forces[:, 2], np.array(pin["forces_eV_A"])[:, 2], atol=1e-7, rtol=0
        )
    return energy, forces, charges


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    for line in Path(__file__).with_name("xtb-6.8.0.jsonl").read_text().splitlines():
        record = json.loads(line)
        cpu = compare(record)
        if cpu is not None and args.device == "cuda":
            gpu = compare(record, "cuda")
            for actual, expected in zip(gpu, cpu):
                print("CUDA minus CPU", actual - expected)
                np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=0)
