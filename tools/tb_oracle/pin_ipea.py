"""Print isolated IPEA-xTB gradient and optional methane ΔSCC pins as JSON Lines."""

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


def pin(case, parameters, acc, vipea=False):
    cmd = ["xtb", "mol.xyz", "--gfn", "1", "--chrg", "0", "--uhf", "0"]
    cmd += ["--vipea"] if vipea else ["--acc", str(acc), "--grad"]
    with tempfile.TemporaryDirectory() as tmp:
        xyz = Path(shutil.copy(case / "mol.xyz", tmp)).read_text().splitlines()
        out = subprocess.run(
            cmd,
            cwd=tmp,
            check=True,
            stdout=subprocess.PIPE,
            text=True,
            env=dict(os.environ, XTBPATH=parameters),
        ).stdout
        if not vipea:
            grad = (Path(tmp) / "gradient").read_text().splitlines()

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
    if vipea:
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
        for name in cases:
            record = pin(args.inputs / name, directory, args.acc)
            print(json.dumps(record, allow_nan=False))
        if args.include_vipea:
            record = pin(args.inputs / "ch4_ipea_vip", directory, args.acc, True)
            print(json.dumps(record, allow_nan=False))
