"""Pin molecular DFTB+ SCC forces and net atomic charges on ordered CHNO pairs."""

import argparse
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from dftb0 import checked_release
from pin_dftb2_k import BOHR, HA, digest, tagged

ROOT = Path(__file__).parent / "inputs/dftbplus/molecular"


def solve(sk, geometry, charge, tol):
    deck = (ROOT / "dftb_in.hsd").read_text()
    deck = deck.replace("./", str(sk.resolve()) + "/").replace("CHARGE", str(charge))
    count = int(geometry.read_text().split()[0])
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "geo.gen").write_bytes(geometry.read_bytes())
        (work / "dftb_in.hsd").write_text(deck.replace("1e-11", str(tol)))
        stdout = subprocess.check_output(["dftb+"], cwd=work)
        program = checked_release(stdout)
        iterations, residual = re.findall(
            r"^\s*(\d+)\s+[-.\dE+]+\s+[-.\dE+]+\s+([-.\dE+]+)\s*$",
            stdout.decode(),
            re.M,
        )[-1]
        if (
            "SCC converged" not in (work / "detailed.out").read_text()
            or not 0 <= float(residual) <= tol
        ):
            raise ValueError(stdout)
        tag = (work / "results.tag").read_text()
        return dict(
            program=program,
            iterations=int(iterations),
            residual=float(residual),
            energy_eV=tagged(tag, "mermin_energy", ())[0] * HA,
            forces_eV_A=[x * HA / BOHR for x in tagged(tag, "forces", (3, count))],
            charges_e=tagged(tag, "gross_atomic_charges", (count,)),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("mio", "threeob", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    records = []
    for name, sk in (("mio", args.mio), ("threeob", args.threeob)):
        pairs = [sk / f"{a}-{b}.skf" for a in "CHNO" for b in "CHNO"]
        for filename, charge in (("formamide.gen", 0), ("protonated.gen", 1)):
            geo = ROOT / filename
            result = solve(sk, geo, charge, 1e-11)
            tight = solve(sk, geo, charge, 1e-12)
            result.update(
                sk=name,
                geometry=filename,
                charge=charge,
                sha256={p.name: digest(p) for p in [geo, ROOT / "dftb_in.hsd", *pairs]},
                tight=tight,
            )
            records.append(json.dumps(result))
    args.output.write_text("\n".join(records) + "\n")


if __name__ == "__main__":
    main()
