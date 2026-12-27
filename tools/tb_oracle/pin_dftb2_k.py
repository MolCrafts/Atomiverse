"""Run DFTB+ 26.1 on the polar multi-k deck and archive its tagged observables."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

HA = 27.211386245988
BOHR = 0.529177210903


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tagged(text, key, shape):
    header = f"{key:<20}:real:{len(shape)}:" + ",".join(map(str, shape))
    body = text.split(header + "\n", 1)[1]
    values = [float(x) for x in re.split(r"\n\w", body, 1)[0].split()]
    if len(values) != math.prod(shape) or not all(map(math.isfinite, values)):
        raise ValueError(f"Invalid {header}")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("executable", "sk-dir", "input", "geometry", "scratch", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    sk = args.sk_dir.resolve()
    deck = args.input.read_text().replace("PLACEHOLDER_SK_DIR", str(sk))
    geometry = args.geometry.read_text()
    record = {
        "program": "DFTB+ 26.1",
        "sha256": {
            p.name: digest(p)
            for p in [
                args.input,
                args.geometry,
                *(sk / f"{a}-{b}.skf" for a in "OH" for b in "OH"),
            ]
        },
        "eV_per_Ha": HA,
        "angstrom_per_bohr": BOHR,
    }
    with TemporaryDirectory(dir=args.scratch) as tmp:
        work = Path(tmp)

        def solve(hsd, gen):
            (work / "geo.gen").write_text(gen)
            (work / "dftb_in.hsd").write_text(hsd)
            output = subprocess.check_output(
                [args.executable.resolve()], cwd=work, text=True
            )
            details = (work / "detailed.out").read_text()
            if "DFTB+ release 26.1 " not in output or "SCC converged" not in details:
                raise ValueError(output)
            return (work / "results.tag").read_text(), details

        tag, details = solve(deck, geometry)
        processed = (work / "dftb_pin.hsd").read_text()
        for setting in (
            "SCCTolerance = 1e-11",
            "EwaldTolerance = 1e-11",
            "Solver = RelativelyRobust",
            "Generations = 6",
            "PrintForces = Yes",
        ):
            if setting not in processed:
                raise ValueError(setting)
        points = list(
            map(
                float, processed.split("KPointsAndWeights = {")[1].split("}")[0].split()
            )
        )
        if points != [-1 / 3, 0, 0, 1, 0, 0, 0, 1, 1 / 3, 0, 0, 1]:
            raise ValueError(points)
        weights = list(
            map(float, re.findall(r"KWEIGHT\s+(\S+)", (work / "band.out").read_text()))
        )
        if weights != [1 / 3] * 3:
            raise ValueError(weights)
        eigen = tagged(tag, "eigenvalues", (48, 3, 1))
        if tagged(tag, "filling", (48, 3, 1)) != ([2] * 32 + [0] * 16) * 3 or max(
            eigen[31::48]
        ) >= min(eigen[32::48]):
            raise ValueError("Expected 32 doubly occupied bands and a common gap")
        (energy,) = tagged(tag, "mermin_energy", ())
        if abs(energy - float(details.split("Total energy:")[1].split()[0])) > 1e-10:
            raise ValueError("Finite-temperature energy or inconsistent output")
        forces = tagged(tag, "forces", (3, 24))
        stress = tagged(tag, "stress", (3, 3))
        record.update(
            weights=weights,
            homo_Ha=max(eigen[31::48]),
            lumo_Ha=min(eigen[32::48]),
            energy_Ha=energy,
            energy_eV=energy * HA,
            scc_Ha=float(details.split("Energy SCC:")[1].split()[0]),
            repulsive_Ha=float(details.split("Repulsive energy:")[1].split()[0]),
            forces_Ha_bohr=forces,
            stress_Ha_bohr3=stress,
            forces_eV_A=[x * HA / BOHR for x in forces],
            stress_eV_A3=[x * HA / BOHR**3 for x in stress],
        )
        # Give Gamma half the weight instead of a third.
        wrong = re.sub(r"(?m)^\s*0\s+0 0 1$", "    0 0 0 2", deck)
        wrong_tag, _ = solve(wrong, geometry)
        record["wrong_weights_eV"] = tagged(wrong_tag, "mermin_energy", ())[0] * HA
        # Generate independent xy strain decks at fixed fractional positions.
        for mode in ("simple", "symmetric"):
            energies = []
            for h in (-1e-4, 1e-4):
                lines = geometry.splitlines()
                for i in range(2, len(lines)):
                    row = lines[i].split()
                    x, y = map(float, row[-3:-1])
                    dx, dy = (h * y, 0) if mode == "simple" else (h * y / 2, h * x / 2)
                    row[-3:-1] = [str(x + dx), str(y + dy)]
                    lines[i] = " ".join(row)
                strained, _ = solve(deck, "\n".join(lines) + "\n")
                energies.extend(tagged(strained, "mermin_energy", ()))
            record[mode + "_xy_Ha"] = energies
    args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
