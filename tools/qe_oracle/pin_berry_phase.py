"""Capture Quantum ESPRESSO 7.6 SCF and Berry summaries on unshifted meshes."""

import argparse
import json
import re
import subprocess
import tempfile
from itertools import product
from pathlib import Path


def capture(pw, inputs, pseudo, scratch, name, spin, displacement):
    data = json.loads((inputs / "cells.json").read_text())[name]
    positions = data["positions"]
    positions[1][2] += displacement
    if name == "h2":
        pseudo = inputs.parent / "pw-spin-smear-stress/H_GTH_PBE_q1.gth"
        symbol, mass, charge = "H", 1.008, 1
    else:
        symbol, mass, charge = "Si", 28.0855, 4
    bands = len(positions) * charge // 2
    grid = data["grid"]
    template = (inputs / "pw.in").read_text()
    result = {"cell": name, "spin": spin, "displacement": displacement, "phases": []}
    with tempfile.TemporaryDirectory(dir=scratch) as work:
        # Keep the occupied-only Berry decks unchanged. Run a separate
        # six-band SCF to expose the indirect gap of the primitive cell.
        axes = [0, 1, 2, 3]
        if name == "si2":
            axes.append(None)
        elif name == "si2-metal":
            axes = [None]
        for direction in axes:
            probe = direction is None
            axis = direction or 0
            states = bands + 2 if probe else bands
            deck = template.format(
                calc="nscf" if axis else "scf",
                pseudo_dir=pseudo.resolve().parent,
                berry=f"lberry=.true., gdir={axis}, nppstr=5" if axis else "",
                nat=len(positions),
                grid=grid,
                spin=spin,
                bands=states,
                mag="tot_magnetization=0" if spin == 2 else "",
                species=f"{symbol} {mass} {pseudo.name}",
                cell="\n".join(" ".join(map(str, row)) for row in data["cell"]),
                positions="\n".join(f"{symbol} {x} {y} {z}" for x, y, z in positions),
            )
            proc = subprocess.run(
                [pw],
                check=False,
                cwd=work,
                input=deck,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            out = proc.stdout

            def read(pattern, out=out, axis=axis):
                match = re.search(pattern, out)
                if not match:
                    raise ValueError(
                        f"{name} spin={spin} axis={axis}: missing {pattern}\n{out[-1500:]}"
                    )
                return match[1]

            if proc.returncode:
                raise RuntimeError(out[-1500:])
            result["version"] = read(r"Program PWSCF v\.(7\.6) ")
            read(r"(JOB DONE\.)")
            read(r"(Exchange-correlation=\s*SLA VWN\s*\(\s*1\s+2(?:\s+0){5}\))")
            read(rf"(Zval\s*=\s*{charge}\.0)")
            read(rf"(FFT dimensions:\s*\(\s*{grid},\s*{grid},\s*{grid}\))")
            read(rf"(number of Kohn-Sham states=\s*{states}\b)")
            count = 20 if axis else 8
            read(rf"(number of k points=\s*{count}\b)")
            # QE can print -1/2 in place of +1/2. Preserve the repeated
            # endpoint along the string, folding only transverse coordinates.
            coords = out.split("cryst. coord.")[-1]
            rows = re.findall(
                r"k\(\s*\d+\) = \(\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\), wk =\s*([\d.]+)",
                coords,
            )
            points = {
                tuple(
                    float(x) if i == axis else float(x) % 1
                    for i, x in enumerate(row[:3], 1)
                )
                for row in rows
            }
            mesh = [
                (0, 0.25, 0.5, 0.75, 1) if i == axis else (0, 0.5) for i in (1, 2, 3)
            ]
            if points != set(product(*mesh)) or len({row[3] for row in rows}) != 1:
                raise ValueError(
                    f"Unexpected k mesh or weights for {name} axis={axis}: {rows}"
                )
            if axis and "not converged" in out:
                raise ValueError(f"Unconverged states for {name} axis={axis}")
            if not axis:
                iterations = int(read(r"convergence has been achieved in\s+(\d+)"))
                if probe:
                    edges = read(
                        r"highest occupied, lowest unoccupied level \(ev\):\s*"
                        r"([-0-9.]+\s+[-0-9.]+)"
                    )
                    result["edges_ev"] = list(map(float, edges.split()))
                    continue
                result["iterations"] = iterations
                result["energy_ry"] = float(
                    read(r"!\s+total energy\s+=\s+([-0-9.]+) Ry")
                )
                continue
            read(r"(Number of k-points per string:\s*5\b)")
            read(r"(Number of different strings\s*:\s*4\b)")
            read(rf"(direction of vector\s+{axis}\b)")
            result["phases"].append(
                {
                    "ionic": float(read(r"Ionic Phase:\s*([-0-9.]+)")),
                    "electronic": float(read(r"Electronic Phase:\s*([-0-9.]+)")),
                    "total": float(read(r"TOTAL PHASE:\s*([-0-9.]+)")),
                    "modulus": int(read(r"MOD_TOT:\s*([12])")),
                }
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pw", default="pw.x")
    parser.add_argument(
        "--inputs", type=Path, default=Path(__file__).parent / "inputs/pw-berry-phase"
    )
    parser.add_argument(
        "--pseudo", type=Path, default=Path("tests/data/pw/Si_lda_nc.upf")
    )
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    cases = [("si2", spin, delta) for spin in (1, 2) for delta in (0, 0.01, 0.02)]
    cases.append(("si2-metal", 1, 0))
    records = []
    for case in cases + [("h2", 1, 0), ("si8", 1, 0)]:
        record = capture(args.pw, args.inputs, args.pseudo, args.scratch, *case)
        records.append(json.dumps(record) + "\n")
        print(records[-1], end="", flush=True)
    args.output.write_text("".join(records))
