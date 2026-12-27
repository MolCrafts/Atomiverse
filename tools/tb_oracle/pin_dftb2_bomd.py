"""Archive printed DFTB+ Verlet states. No trajectory observable is reconstructed."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

INPUTS = Path(__file__).parent / "inputs/dftbplus"
DECK = INPUTS / "h2o_mio_bomd/dftb_in.hsd"
GEO = INPUTS / "h2o_mio_scc/geo.gen"
MIO = {
    "H-H": "a1af8e00eac30f9bda0b883c3db053a611f1de77ce2045ebc32fa6f65391c26a",
    "H-O": "b6d5e6fcfc5388599b53560880f15e10aebe3c1e518f63d39593b6e0f94ea6e3",
    "O-H": "e1a11aece87fdddafbfe0f9f5c52fa48b083e630ab78d314840c38088f8097aa",
    "O-O": "eace60d806b8c77325e595495a2a472feacf7157482bfb9a6ef8785f888938cf",
}


def link_mio(folder, sk):
    for pair, digest in MIO.items():
        source = sk.resolve() / f"{pair}.skf"
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"wrong mio-1-1 identity for {pair}")
        (folder / source.name).symlink_to(source)


def scc_records(stdout, tol):
    if "DFTB+ release 26.1 " not in stdout or "NVE ensemble" not in stdout:
        raise ValueError("expected DFTB+ 26.1 NVE")
    for i, part in enumerate(stdout.split("***  Geometry step:")[1:]):
        iterations, residual = re.findall(
            r"^\s*(\d+)\s+[-.\dE+]+\s+[-.\dE+]+\s+([-.\dE+]+)\s*$", part, re.M
        )[-1]
        if int(part.split()[0]) != i or not (
            0 <= float(residual) <= tol and 1 <= int(iterations) <= 200
        ):
            raise ValueError(f"invalid SCC at step {i}")
        yield int(iterations), float(residual)


def trajectory(args, steps, tol):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        link_mio(folder, args.sk_dir)
        (folder / "geo.gen").write_bytes(args.geometry.read_bytes())
        deck = (
            args.deck.read_text()
            .replace("Steps = 8", f"Steps = {steps}")
            .replace("TimeStep [fs] = 0.1", f"TimeStep [fs] = {0.8 / steps}")
            .replace("1e-10", str(tol))
        )
        (folder / "dftb_in.hsd").write_text(deck)
        stdout = subprocess.check_output([args.dftbplus], cwd=folder, text=True)
        md = (folder / "md.out").read_text().split("MD step:")[1:]
        xyz = (folder / "geo_end.xyz").read_text().splitlines()
        if len(xyz) != 5 * (steps + 1):
            raise ValueError("unexpected XYZ trajectory length")
        for i, energy, (count, residual) in zip(
            range(steps + 1), md, scc_records(stdout, tol), strict=True
        ):
            block = xyz[i * 5 : i * 5 + 5]
            atoms = [line.split() for line in block[2:]]
            if (
                int(block[0]) != 3
                or any(len(a) != 11 for a in atoms)
                or block[1] != f"MD iter: {i}"
                or int(energy.split()[0]) != i
                or [a[0] for a in atoms] != ["O", "H", "H"]
            ):
                raise ValueError(f"inconsistent frame {i}")
            row = dict(step=i, iterations=count, residual=residual)
            for name, index in [("position", 1), ("velocity", 5), ("force", 8)]:
                row[name] = [float(x) for a in atoms for x in a[index : index + 3]]
            for name, label in [
                ("potential", "Potential Energy"),
                ("kinetic", "MD Kinetic Energy"),
                ("total", "Total MD Energy"),
            ]:
                row[name] = float(energy.split(label + ":")[1].split()[0])
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dftbplus", default="dftb+")
    parser.add_argument("--sk-dir", type=Path, required=True)
    parser.add_argument("--deck", type=Path, default=DECK)
    parser.add_argument("--geometry", type=Path, default=GEO)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        dict(
            version="DFTB+ 26.1",
            sha256=MIO,
            inputs=[
                hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (args.deck, args.geometry)
            ],
            units="fs, Angstrom, Angstrom/ps, eV/Angstrom, Hartree",
        )
    ]
    for steps in (8, 16, 32):
        for run, tol in [("nominal", 1e-10), ("tight", 1e-12), ("repeat", 1e-10)]:
            for state in trajectory(args, steps, tol):
                rows.append(dict(run=run, dt_fs=0.8 / steps, **state))
    args.output.write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
    )
