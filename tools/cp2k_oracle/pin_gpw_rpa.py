"""Collect periodic H2 and H4 PBE and RI-RPA energies from CP2K 2026.2."""

import argparse
import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory


def run(deck, cp2k):
    with TemporaryDirectory() as work:
        if "RI_63_F" in deck:
            # Extend the local CP2K data in scratch only, with four f shells.
            source = Path(os.environ["CP2K_DATA_DIR"], "BASIS_RI_MOLOPT")
            lines = source.read_text().splitlines()
            start = next(
                i
                for i, line in enumerate(lines)
                if line.split() == ["H", "RI_63_7_7_7_0_0_0_0_4.6e-07"]
            )
            shells = lines[start + 2 : start + 44]
            for i, exponent in enumerate((0.15, 0.4, 1.1, 3.0), 22):
                shells.extend([f" {i} 3 3 1 1", f" {exponent} 1.0"])
            Path(work, "extended").write_text(
                "H RI_63_F\n 25\n" + "\n".join(shells) + "\n"
            )
            deck = deck.replace("BASIS_RI_MOLOPT", "extended")
        Path(work, "input.inp").write_text(deck)
        result = subprocess.run(
            [cp2k, "-i", "input.inp"],
            cwd=work,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
    out = result.stdout
    if (
        result.returncode
        or "PROGRAM ENDED AT" not in out
        or "SCF run NOT converged" in out
        or "CP2K version 2026.2" not in out
    ):
        raise ValueError(out[-2000:])

    def one(pattern):
        (value,) = re.findall(pattern, out, re.MULTILINE)
        return value

    record = dict(
        steps=int(one(r"SCF run converged in\s+(\d+) steps")),
        scf=float(one(r"^ +Total energy: +(-?\d+\.\d+)$")),
        total=float(one(r"^ ENERGY\| Total FORCE_EVAL .*? +(-?\d+\.\d+)$")),
    )
    if "&RI_RPA" in deck:
        if "COULOMB" != one(r"RI_INFO\| RI metric: +(\S+)"):
            raise ValueError("Expected the Coulomb metric")
        for key in ("occupied", "virtual"):
            record[key] = int(
                one(r"GENERAL_INFO\| Number of " + key + r" orbitals: +(\d+)")
            )
        record["aux"] = int(
            one(r"RI_INFO\| Number of auxiliary basis functions: +(\d+)")
        )
        record["corr"] = float(one(r"^ +RI-RPA energy += +(-?\d+\.\d+)$"))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cp2k", default="cp2k.psmp")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    version = subprocess.check_output([args.cp2k, "--version"], text=True)
    print(version, flush=True)
    ref, rpa = [
        (args.inputs / f"{name}.inp").read_text() for name in ("reference", "rpa")
    ]

    def collect(settings):
        atoms, cutoff, eps, points, minimax, aux = settings

        def render(deck):
            if atoms == 4:
                deck = deck.replace(
                    "  &END COORD", "   H 1.2 1.4 1.5\n   H 2.5 1.6 1.9\n  &END COORD"
                )
            return (
                deck.replace("CUTOFF 80", f"CUTOFF {cutoff}")
                .replace("EPS_SCF 1.0E-10", f"EPS_SCF {eps}")
                .replace("QUADRATURE_POINTS 32", f"QUADRATURE_POINTS {points}")
                .replace("MINIMAX_QUADRATURE F", f"MINIMAX_QUADRATURE {minimax}")
                .replace("RI_63_7_7_7_0_0_0_0_4.6e-07", aux)
            )

        a = run(render(ref), args.cp2k)
        b = run(render(rpa), args.cp2k)
        if (b["occupied"], b["virtual"]) != (atoms // 2, 3 * atoms // 2) or abs(
            a["scf"] - b["scf"]
        ) > 5e-7:
            raise ValueError((a, b))
        row = json.dumps(
            dict(
                version=version.splitlines()[0].strip(),
                atoms=atoms,
                cutoff=cutoff,
                eps=eps,
                points=points,
                minimax=minimax,
                basis=aux,
                reference=a,
                rpa=b,
            )
        )
        print(row, flush=True)
        return row

    large = "RI_63_7_7_7_0_0_0_0_4.6e-07"
    cases = [
        (n, *case)
        for n in (2, 4)
        for case in [
            (80, 1e-10, 32, "F", large),
            (160, 1e-10, 32, "F", large),
            (320, 1e-10, 32, "F", large),
            (320, 1e-11, 32, "F", large),
            (480, 1e-11, 32, "F", large),
            (320, 1e-11, 32, "F", "RI_63_F"),
            (320, 1e-11, 64, "F", large),
            (320, 1e-11, 16, "F", large),
            (320, 1e-11, 16, "T", large),
            (320, 1e-11, 32, "F", "RI_41_6_5_4_0_0_0_0_9.6e-07"),
        ]
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(collect, cases))
    args.output.write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
