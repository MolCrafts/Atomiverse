"""Parse a completed QE 7.6 Gamma FD calculation into a periodic benchmark pin."""

import argparse
import importlib
import json
import re
from pathlib import Path

capture = importlib.import_module("tools.qe_oracle.inputs.pw-spin-smear-stress.capture")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("si2-rks-pbesol", "h3-uks-pbesol"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    text = args.output.read_text()
    record = capture.parse(text)
    if not re.search(r"Program PWSCF\s+v\.\s*7\.6\s", text) or not record["converged"]:
        raise ValueError("Expected a converged QE 7.6 calculation")
    if not re.search(r"Exchange-correlation=\s*PBESOL\b", text):
        raise ValueError("Expected PBEsol")
    spin = args.case == "h3-uks-pbesol"
    if spin and abs(record["magnetization_e"] or 0) <= 0.1:
        raise ValueError("Expected magnetic H3")
    if (record["entropy_energy_ry"] or 0) >= -1e-5:
        raise ValueError("Missing nontrivial -TS")
    forces = [[value / 2 for value in row] for row in record["forces_ry_bohr"]]
    if len(forces) != (3 if spin else 2) or not record["stress_tensor_ry_bohr3"]:
        raise ValueError("Incomplete force or stress table")
    if max(abs(value) for row in forces for value in row) <= 1e-3:
        raise ValueError("Trivial force reference")
    pin = {
        "case": args.case, "engine": "pw.x", "version": "7.6", "converged": True,
        "entropy_energy_ry": record["entropy_energy_ry"],
        "magnetization_e": record["magnetization_e"],
        "observables": {
            "energy_hartree": record["energy_ry"] / 2,
            "forces_hartree_per_bohr": forces,
            "stress": record["stress_voigt_ev_ang3"],
        },
    }
    print(json.dumps(pin, allow_nan=False))


if __name__ == "__main__":
    main()
