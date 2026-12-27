"""Print isolated IPEA-xTB gradient, Hessian or ΔSCC pins as JSON Lines."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

HESSIAN_ATOMS = {"ch4_ipea_hess": 5, "gly10_ipea_hess": 73}


def pin(case, parameters, acc, vipea=False, hessian=False):
    cmd = ["xtb", "mol.xyz", "--gfn", "1", "--chrg", "0", "--uhf", "0"]
    if hessian and case.name == "gly10_ipea_hess":
        cmd += ["--etemp", "0", "--iterations", "250"]
    if vipea:
        cmd.append("--vipea")
    else:
        cmd += ["--acc", str(acc)]
        cmd += ["--hess", "--input", "xcontrol"] if hessian else ["--grad"]
    with tempfile.TemporaryDirectory() as tmp:
        if hessian:
            shutil.copy(case.parent / "ch4_ipea_hess" / "xcontrol", tmp)
        xyz = Path(shutil.copy(case / "mol.xyz", tmp)).read_text().splitlines()
        out = subprocess.run(
            cmd,
            cwd=tmp,
            check=True,
            stdout=subprocess.PIPE,
            text=True,
            env=dict(os.environ, XTBPATH=parameters),
        ).stdout
        if hessian:
            raw = (Path(tmp) / "hessian.out").read_text().split()
            projected = (Path(tmp) / "hessian").read_text().split()
            spectrum = (Path(tmp) / "vibspectrum").read_text().splitlines()
        elif not vipea:
            grad = (Path(tmp) / "gradient").read_text().splitlines()
            charges = (Path(tmp) / "charges").read_text().split()

    version = re.search(r"xtb version (\S+)", out)
    banner = "I P E A - x T B"
    converged = re.search(
        r"convergence criteria satisfied after\s+(\d+) iterations", out
    )
    if not version or banner not in out or not converged or "FAILED" in out.upper():
        raise ValueError(f"{case}: expected converged IPEA-xTB output")
    record = {
        "case": case.name,
        "xtb": version[1],
        "banner": banner,
        "command": cmd,
        "xyz_angstrom": xyz[2:],
        "iterations": int(converged[1]),
    }
    if hessian:
        # xtb writes each Cartesian column in consecutive Fortran records.
        n = 3 * int(xyz[0])
        atoms = HESSIAN_ATOMS[case.name]
        if projected[0] != "$hessian" or n != 3 * atoms or len(xyz) != atoms + 2:
            raise ValueError(f"{case}: unexpected geometry or projected Hessian")
        if projected[-1] == "$end":
            projected.pop()
        for key, values in (("raw", raw), ("projected", projected[1:])):
            if len(values) != n * n:
                raise ValueError(f"invalid {key} Hessian length {len(values)}")
            record[key + "_Eh_bohr2"] = [
                list(map(float, values[i::n])) for i in range(n)
            ]
        modes = [line.split() for line in spectrum if line.strip()[:1].isdigit()]
        if [int(row[0]) for row in modes] != list(range(1, n + 1)):
            raise ValueError("incomplete vibrational spectrum")
        record["frequencies_cm1"] = [float(row[2]) for row in modes[6:]]
        for key, label in (
            ("step_bohr", "step length"),
            ("scc_accuracy", "SCC accuracy"),
            ("scf_Eh", "-> SCF convergence"),
            ("wf_e", "-> wf. convergence"),
            ("energy_Eh", "TOTAL ENERGY"),
        ):
            record[key] = float(out.split(label)[1].lstrip(" :").split()[0])
        if (
            "Numerical Hessian" not in out
            or record["step_bohr"] != 0.00189  # printed to five places
            or record["scc_accuracy"] != 0.01
            or record["scf_Eh"] != 1e-8
            or record["wf_e"] != 2e-7
            or "NOT CONVERGED" in out.upper()
        ):
            raise ValueError(f"{case}: check Hessian step and SCC convergence")
    elif vipea:
        for key in ("IP", "EA"):
            record[key + "_eV"] = float(
                out.split(f"delta SCC {key} (eV):")[1].split()[0]
            )
    else:
        n = int(xyz[0])
        rows = [line.split() for line in grad[2 : n + 2]]
        g = [list(map(float, line.split())) for line in grad[n + 2 : -1]]
        if (
            grad[0] != "$grad"
            or grad[-1] != "$end"
            or len(g) != n
            or any(len(v) != 3 for v in g)
            or [r[3] for r in rows] != [r.split()[0] for r in xyz[2:]]
        ):
            raise ValueError(f"{case}: invalid gradient")
        if len(charges) != n:
            raise ValueError(f"{case}: incomplete atomic charges")
        record["charges_e"] = list(map(float, charges))
        record["gradient_Eh_bohr"] = g
        record["forces_eV_A"] = [
            [-x * 27.211386245988 * 1.8897261245650618 for x in v] for v in g
        ]
        for label in (
            "TOTAL ENERGY",
            "SCC energy",
            "repulsion energy",
            "dispersion energy",
        ):
            record[label + "_Eh"] = float(out.split(label)[1].split()[0])
    return record


@contextmanager
def staged_ipea(parameters):
    """Select the verified IPEA file under xtb's GFN1 lookup name."""
    with tempfile.TemporaryDirectory() as directory:
        staged = Path(directory) / "param_gfn1-xtb.txt"
        shutil.copyfile(parameters, staged)
        if hashlib.sha256(staged.read_bytes()).hexdigest() != (
            "08a39b7854b915501d8ba87b7d3330f28932f293479a0dc52b502f039c19f122"
        ):
            raise ValueError("unexpected IPEA parameters")
        yield directory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parameters", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--acc", type=float, default=0.01)
    parser.add_argument("--include-methane", action="store_true")
    parser.add_argument("--include-vipea", action="store_true")
    parser.add_argument(
        "--hessian-only",
        nargs="?",
        const="ch4_ipea_hess",
        choices=HESSIAN_ATOMS,
    )
    args = parser.parse_args()
    cases = [
        "h2o_gfn1_offeq_grad",
        "nh3_gfn0_offeq_grad",
        "h2o_ipea_tilted",
        "ch2o_ipea_offeq",
        "h2o_pair_ipea_switch",
    ]
    if args.include_methane:
        cases += ["ch4_ipea", "ch4_ipea_offeq_grad"]
    with staged_ipea(args.parameters) as directory:
        if args.hessian_only:
            record = pin(args.inputs / args.hessian_only, directory, args.acc, hessian=True)
            print(json.dumps(record, allow_nan=False))
        else:
            for name in cases:
                record = pin(args.inputs / name, directory, args.acc)
                print(json.dumps(record, allow_nan=False))
            if args.include_vipea:
                record = pin(args.inputs / "ch4_ipea_vip", directory, args.acc, True)
                print(json.dumps(record, allow_nan=False))
