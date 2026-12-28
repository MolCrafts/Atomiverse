"""Pin QE 7.6 Si2 PBEsol charge cutoffs using the archived GTH deck."""

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from pin_pbe_family import one, parse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pw", "source", "scratch", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    case = "si2-rks-pbesol"
    source = args.source / case
    base = (source / "input.in").read_text()
    records = []
    for label, cutoff in (
        ("default", None),
        ("explicit", 48),
        ("dense", 72),
        ("skew", 72),
        ("automatic", 72),
    ):
        deck = base.replace(" ecutrho=48.0,", f" ecutrho={cutoff}," if cutoff else "")
        if label == "skew":
            deck = deck.replace("0 6 0", "0.4 6 0")
        if label == "automatic":
            deck = re.sub(r"^ nr1=.*\n", "", deck, flags=re.M)
        with TemporaryDirectory(dir=args.scratch) as directory:
            shutil.copy(source / "Si_GTH_PBE_q4.gth", directory)
            run = subprocess.run(
                [args.pw],
                input=deck,
                cwd=directory,
                text=True,
                stdout=subprocess.PIPE,
                check=True,
            )
        energy, forces, stress = parse(run.stdout, case)
        count, dims = one(
            r"Dense\s+grid:\s*(\d+).*FFT dimensions:\s*\(([^)]*)\)",
            run.stdout,
            "dense grid",
        )
        records.append(
            dict(
                case=label,
                version="QE 7.6",
                ecutrho_ry=cutoff,
                grid=list(map(int, dims.split(","))),
                density_modes=int(count),
                energy_ha=energy,
                forces_ha_bohr=forces,
                stress_ha_bohr3=stress,
            )
        )
        print(json.dumps(records[-1]), flush=True)
    args.output.write_text("".join(json.dumps(row) + "\n" for row in records))


if __name__ == "__main__":
    main()
