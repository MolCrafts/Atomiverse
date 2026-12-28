"""Capture the restricted Si primitive or conventional cell with QE and Wannier90."""

import argparse
import json
from itertools import product
import re
import subprocess
import tempfile
from pathlib import Path


def cubic(size):
    repeat = {8: 1, 64: 2}[size]
    length = 5.43 * repeat
    basis = [(0, 0, 0), (0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0)]
    origins = [
        tuple((x + y) / repeat for x, y in zip(site, t))
        for t in product(range(repeat), repeat=3)
        for site in basis
    ]
    bonds = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    return dict(
        cell=[[length * int(i == j) for j in range(3)] for i in range(3)],
        positions=[
            [x + d / repeat for x in site] for site in origins for d in (0, 0.25)
        ],
        trials=[
            [
                round(((x + y / (8 * repeat) + 0.5) % 1 - 0.5) * length, 10)
                for x, y in zip(site, bond)
            ]
            for site in origins
            for bond in bonds
        ],
        grid=32 * repeat,
    )


def capture(work, size=2, derivatives=True):
    inputs = Path(__file__).resolve().parent / "inputs"
    decks = inputs / "pw-wannier"
    berry = inputs / "pw-berry-phase"
    data = json.loads((berry / "cells.json").read_text())["si2"]
    if size != 2:
        data = cubic(size)
    cell = "\n".join(" ".join(map(str, row)) for row in data["cell"])
    positions = "\n".join(f"Si {x} {y} {z}" for x, y, z in data["positions"])
    template = (berry / "pw.in").read_text().split("K_POINTS")[0]
    if size != 2:
        # ΩI is first order in orbital errors, unlike the stationary energy.
        template = template.replace("1.d-10", "1.d-13").replace("1.d-12", "1.d-14")
    if size == 64:
        # Match the lattice in pw_setup.cpp before comparing extensive ΩI.
        template = template.replace("1.d-13", "1.d-15").replace("1.d-14", "1.d-15")
        template = template.replace("CELL_PARAMETERS angstrom", "CELL_PARAMETERS bohr")
    mesh = (decks / "nscf.in").read_text()
    points = "\n".join(row.rsplit(" ", 1)[0] for row in mesh.splitlines()[2:])
    (work / "si.win").write_text(
        (decks / "si.win")
        .read_text()
        .format(cell=cell, positions=positions, points=points)
    )

    if size != 2:
        win = work / "si.win"
        text = win.read_text().replace("= 4\n", f"= {2 * size}\n")
        projections = "\n".join(
            "c=" + ",".join(map(str, t)) + ":s" for t in data["trials"]
        )
        win.write_text(
            re.sub(
                "begin projections.*?end projections",
                "begin projections\n" + projections + "\nend projections",
                text,
                flags=re.S,
            )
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

    if size == 64:
        cell = "\n".join(
            " ".join(str(x * 1.8897259886) for x in row) for row in data["cell"]
        )
    for calc in ("scf", "nscf"):
        deck = template.format(
            calc=calc,
            pseudo_dir=inputs.parents[2] / "tests/data/pw",
            berry="tstress=.true., tprnfor=.true.,"
            if derivatives and calc == "scf"
            else "",
            nat=size,
            grid=data["grid"],
            spin=1,
            bands=2 * size,
            mag="",
            species="Si 28.0855 Si_lda_nc.upf",
            cell=cell,
            positions=positions,
        )
        (work / f"{calc}.in").write_text(
            deck
            + (
                mesh
                if size != 2 or calc == "nscf"
                else "K_POINTS automatic\n2 2 2 0 0 0\n"
            )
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
    if len(rows) != 2 * size:
        raise ValueError(out[-2000:])
    extra = {}
    if derivatives:
        extra["forces_ry_bohr"] = [
            list(map(float, line.split()))
            for line in re.findall(r"atom +\d+ +type +\d+ +force = *(.*)", scf)
        ][:size]
        stress = re.split(r"total +stress", scf)[-1].splitlines()[1:4]
        extra["stress_ry_bohr3"] = [
            list(map(float, line.split()[:3])) for line in stress
        ]
        assert len(extra["forces_ry_bohr"]) == size and len(stress) == 3
    if size != 2:
        links = (
            (work / "si.nnkp")
            .read_text()
            .split("begin nnkpts")[1]
            .split("end nnkpts")[0]
            .strip()
            .splitlines()
        )
        actual = {tuple(map(int, line.split())) for line in links[1:]}
        expected = set()
        for i, point in enumerate(product(range(2), repeat=3)):
            for d in range(3):
                for sign in (-1, 1):
                    other = list(point)
                    other[d] += sign
                    wrap = [0] * 3
                    wrap[d], other[d] = divmod(other[d], 2)
                    expected.add(
                        (i + 1, 1 + 4 * other[0] + 2 * other[1] + other[2], *wrap)
                    )
        assert actual == expected and len(links) == 49
    return {
        **extra,
        "atoms": size,
        "invariant_ang2": float(re.search(r"Omega I\s*=\s*([\d.]+)", final)[1]),
        "qe": re.search(r"Program PWSCF v\.(\S+)", scf)[1],
        "wannier90": re.search(r"Release:\s*([\d.]+)", out)[1],
        "energy_ry": float(re.search(r"!\s+total energy\s+=\s+([-\d.]+)", scf)[1]),
        "scf_iterations": int(
            re.search(r"convergence has been achieved in\s+(\d+)", scf)[1]
        ),
        "iterations": int(re.findall(r"^\s*(\d+) .*?<-- CONV", out, re.M)[-1]),
        "bands": 2 * size,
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
    parser.add_argument("--size", type=int, choices=[2, 8, 64], default=2)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.scratch) as directory:
        line = json.dumps(capture(Path(directory), args.size))
    args.output.write_text(line + "\n")
    print(line)
