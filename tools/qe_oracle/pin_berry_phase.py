"""Capture Quantum ESPRESSO 7.6 SCF and Berry summaries on unshifted meshes."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile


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
    result = dict(cell=name, spin=spin, displacement=displacement, phases=[])
    with tempfile.TemporaryDirectory(dir=scratch) as work:
        for axis in range(4):
            deck = template.format(
                calc="nscf" if axis else "scf", pseudo_dir=pseudo.resolve().parent,
                berry=f"lberry=.true., gdir={axis}, nppstr=5" if axis else "",
                nat=len(positions), grid=grid, spin=spin, bands=bands,
                mag="tot_magnetization=0" if spin == 2 else "",
                species=f"{symbol} {mass} {pseudo.name}",
                cell="\n".join(" ".join(map(str, row)) for row in data["cell"]),
                positions="\n".join(f"{symbol} {x} {y} {z}" for x, y, z in positions),
            )
            proc = subprocess.run([pw], cwd=work, input=deck, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            out = proc.stdout

            def read(pattern):
                match = re.search(pattern, out)
                if not match:
                    print("\n".join(line for line in out.splitlines() if any(key in line for key in ("strings", "k points=", "Phase", "PHASE", "Zval", "FFT dimensions"))))
                    raise ValueError(f"{name} spin={spin} axis={axis}: missing {pattern}\n{out[-1500:]}")
                return match[1]

            if proc.returncode:
                raise RuntimeError(out[-1500:])
            result["version"] = read(r"Program PWSCF v\.(7\.6) ")
            read(r"(JOB DONE\.)")
            read(r"(Exchange-correlation=\s*SLA VWN\s*\(\s*1\s+2(?:\s+0){5}\))")
            read(rf"(Zval\s*=\s*{charge}\.0)")
            read(rf"(FFT dimensions:\s*\(\s*{grid},\s*{grid},\s*{grid}\))")
            read(rf"(number of Kohn-Sham states=\s*{bands}\b)")
            count = 20 if axis else 8
            read(rf"(number of k points=\s*{count}\b)")
            if not axis:
                result["iterations"] = int(read(r"convergence has been achieved in\s+(\d+)"))
                result["energy_ry"] = float(read(r"!\s+total energy\s+=\s+([-0-9.]+) Ry"))
                continue
            read(r"(Number of k-points per string:\s*5\b)")
            read(r"(Number of different strings\s*:\s*4\b)")
            read(rf"(direction of vector\s+{axis}\b)")
            result["phases"].append(dict(
                ionic=float(read(r"Ionic Phase:\s*([-0-9.]+)")),
                electronic=float(read(r"Electronic Phase:\s*([-0-9.]+)")),
                total=float(read(r"TOTAL PHASE:\s*([-0-9.]+)")),
                modulus=int(read(r"MOD_TOT:\s*([12])")),
            ))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pw", default="pw.x")
    parser.add_argument("--inputs", type=Path, default=Path(__file__).parent / "inputs/pw-berry-phase")
    parser.add_argument("--pseudo", type=Path, default=Path("tests/data/pw/Si_lda_nc.upf"))
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    cases = [("si2", spin, delta) for spin in (1, 2) for delta in (0, .02)]
    records = []
    for case in cases + [("h2", 1, 0), ("si8", 1, 0)]:
        record = capture(args.pw, args.inputs, args.pseudo, args.scratch, *case)
        records.append(json.dumps(record) + "\n")
        print(records[-1], end="", flush=True)
    args.output.write_text("".join(records))
