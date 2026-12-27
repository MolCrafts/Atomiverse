"""Capture the restricted Si primitive cell with QE and Wannier90."""

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path


def capture(work):
    inputs = Path(__file__).resolve().parent / "inputs"
    decks = inputs / "pw-wannier"
    berry = inputs / "pw-berry-phase"
    data = json.loads((berry / "cells.json").read_text())["si2"]
    cell = "\n".join(" ".join(map(str, row)) for row in data["cell"])
    positions = "\n".join(f"Si {x} {y} {z}" for x, y, z in data["positions"])
    template = (berry / "pw.in").read_text().split("K_POINTS")[0]
    mesh = (decks / "nscf.in").read_text()
    points = "\n".join(row.rsplit(" ", 1)[0] for row in mesh.splitlines()[2:])
    (work / "si.win").write_text(
        (decks / "si.win")
        .read_text()
        .format(cell=cell, positions=positions, points=points)
    )

    def run(*args):
        proc = subprocess.run(
            args, cwd=work, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        if proc.returncode or (
            args[0] != "wannier90.x" and "JOB DONE." not in proc.stdout
        ):
            raise RuntimeError(proc.stdout[-1500:])
        return proc.stdout

    for calc in ("scf", "nscf"):
        deck = template.format(
            calc=calc,
            pseudo_dir=inputs.parents[2] / "tests/data/pw",
            berry="",
            nat=2,
            grid=data["grid"],
            spin=1,
            bands=4,
            mag="",
            species="Si 28.0855 Si_lda_nc.upf",
            cell=cell,
            positions=positions,
        )
        (work / f"{calc}.in").write_text(
            deck + (mesh if calc == "nscf" else "K_POINTS automatic\n2 2 2 0 0 0\n")
        )
        output = run("pw.x", "-in", f"{calc}.in")
        if calc == "nscf" and "not converged" in output:
            raise ValueError(output[-1500:])
        if calc == "scf":
            scf = output
    run("wannier90.x", "-pp", "si")
    run("pw2wannier90.x", "-in", str(decks / "pw2wan.in"))
    run("wannier90.x", "si")
    out = (work / "si.wout").read_text()
    final = out.split("Final State")[-1]
    rows = re.findall(r"WF centre and spread\s+\d+\s+\((.*?)\)\s+([\d.]+)", final)
    if len(rows) != 4:
        raise ValueError(out[-2000:])
    return {
        "qe": re.search(r"Program PWSCF v\.(\S+)", scf)[1],
        "wannier90": re.search(r"Release:\s*([\d.]+)", out)[1],
        "energy_ry": float(re.search(r"!\s+total energy\s+=\s+([-\d.]+)", scf)[1]),
        "scf_iterations": int(
            re.search(r"convergence has been achieved in\s+(\d+)", scf)[1]
        ),
        "iterations": int(re.findall(r"^\s*(\d+) .*?<-- CONV", out, re.M)[-1]),
        "bands": 4,
        "mesh": [2, 2, 2],
        "projection": "bond-centered s",
        "centers_ang": [list(map(float, xyz.split(","))) for xyz, _ in rows],
        "spreads_ang2": [float(value) for _, value in rows],
        "total_ang2": float(
            re.search(r"Sum of centres and spreads.*?\)\s+([\d.]+)", final)[1]
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.scratch) as directory:
        line = json.dumps(capture(Path(directory)))
    args.output.write_text(line + "\n")
    print(line)
