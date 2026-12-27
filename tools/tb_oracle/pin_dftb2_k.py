"""Run DFTB+ 26.1 on periodic water or diamond and archive its tagged observables."""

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


GEN_SCALE = 0.529177249 / BOHR  # DFTB+ 26.1 common/constants.F90


def scale_gen(geometry, factor):
    """Scale Cartesian GEN positions, origin and lattice together."""
    lines = geometry.splitlines()
    for i in range(2, len(lines)):
        row = lines[i].split()
        row[-3:] = [str(float(x) * factor) for x in row[-3:]]
        lines[i] = " ".join(row)
    return "\n".join(lines) + "\n"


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
    parser.add_argument(
        "--gamma", action="store_true", help="Pin Γ and three simple shears"
    )
    args = parser.parse_args()
    sk = args.sk_dir.resolve()
    deck = args.input.read_text().replace("PLACEHOLDER_SK_DIR", str(sk))
    geometry = args.geometry.read_text()
    carbon = geometry.splitlines()[1].split() == ["C"]
    if carbon and args.gamma:
        parser.error("--gamma requires the water deck")
    species = "C" if carbon else "OH"
    atoms, orbitals, occupied = (512, 2048, 1024) if carbon else (24, 48, 32)
    record = {
        "program": "DFTB+ 26.1",
        "sha256": {
            p.name: digest(p)
            for p in [
                args.input,
                args.geometry,
                *(sk / f"{a}-{b}.skf" for a in species for b in species),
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
        expected = (
            [0, 0, 0, 1]
            if args.gamma
            else [-1 / 3, 0, 0, 1, 0, 0, 0, 1, 1 / 3, 0, 0, 1]
        )
        if carbon:
            expected = [
                v
                for y in (-0.25, 0.25)
                for z in (-0.25, 0.25)
                for v in (-0.25, y, z, 1)
            ]
        if points != expected:
            raise ValueError(points)
        weights = list(
            map(float, re.findall(r"KWEIGHT\s+(\S+)", (work / "band.out").read_text()))
        )
        nk = len(expected) // 4
        if weights != [1 / nk] * nk:
            raise ValueError(weights)
        shape = (orbitals, nk, 1)
        eigen = tagged(tag, "eigenvalues", shape)
        filling = [2] * occupied + [0] * (orbitals - occupied)
        homo = max(eigen[occupied - 1 :: orbitals])
        lumo = min(eigen[occupied::orbitals])
        if tagged(tag, "filling", shape) != filling * nk or homo >= lumo:
            raise ValueError(
                f"Expected {occupied} doubly occupied bands and a common gap"
            )
        (energy,) = tagged(tag, "mermin_energy", ())
        if abs(energy - float(details.split("Total energy:")[1].split()[0])) > 1e-10:
            raise ValueError("Finite-temperature energy or inconsistent output")
        forces = tagged(tag, "forces", (3, atoms))
        stress = tagged(tag, "stress", (3, 3))
        record.update(
            weights=weights,
            homo_Ha=homo,
            lumo_Ha=lumo,
            energy_Ha=energy,
            energy_eV=energy * HA,
            scc_Ha=float(details.split("Energy SCC:")[1].split()[0]),
            repulsive_Ha=float(details.split("Repulsive energy:")[1].split()[0]),
            forces_Ha_bohr=forces,
            stress_Ha_bohr3=stress,
            forces_eV_A=[x * HA / BOHR for x in forces],
            stress_eV_A3=[x * HA / BOHR**3 for x in stress],
        )
        if carbon:
            # Undo the GEN conversion for an independent negative control.
            raw, _ = solve(deck, scale_gen(geometry, 1 / GEN_SCALE))
            record.update(
                unscaled_eV=tagged(raw, "mermin_energy", ())[0] * HA,
                h0_Ha=float(details.split("Energy H0:")[1].split()[0]),
                charges=tagged(tag, "gross_atomic_charges", (atoms,)),
                orbitals=orbitals,
                occupied=occupied,
            )
            strains = ()
        elif args.gamma:
            strains = ("simple_xy", "simple_xz", "simple_yz")
        else:
            # Give Gamma half the weight instead of a third.
            wrong = re.sub(r"(?m)^\s*0\s+0 0 1$", "    0 0 0 2", deck)
            wrong_tag, _ = solve(wrong, geometry)
            record["wrong_weights_eV"] = tagged(wrong_tag, "mermin_energy", ())[0] * HA
            strains = ("simple_xy", "symmetric_xy")
        for mode in strains:
            i, j = ("xyz".index(axis) - 3 for axis in mode[-2:])
            energies = []
            for h in (-1e-4, 1e-4):
                lines = geometry.splitlines()
                for line in range(2, len(lines)):
                    row = lines[line].split()
                    x, y = float(row[i]), float(row[j])
                    dx, dy = (
                        (h * y, 0)
                        if mode.startswith("simple")
                        else (h * y / 2, h * x / 2)
                    )
                    row[i], row[j] = str(x + dx), str(y + dy)
                    lines[line] = " ".join(row)
                strained, _ = solve(deck, "\n".join(lines) + "\n")
                energies.extend(tagged(strained, "mermin_energy", ()))
            record[mode + "_Ha"] = energies
    args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
