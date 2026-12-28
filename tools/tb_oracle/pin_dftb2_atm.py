"""Pin paired DFTB+ DftD3 runs with and without the Axilrod–Teller–Muto term."""

import argparse
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from pin_dftb2_k import BOHR, GEN_SCALE, HA, digest, scale_gen, tagged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("executable", "sk-dir", "input", "scratch", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    sk = args.sk_dir.resolve()
    template = args.input / "atm.hsd"
    files = [template, *(sk / f"{a}-{b}.skf" for a in "OH" for b in "OH")]
    records = []
    for path in sorted(args.input.glob("*.gen")):
        if path.stem == "benzene":  # Carbon uses the standalone dispersion pin.
            continue
        geometry = path.read_text()
        n, kind = geometry.splitlines()[0].split()
        deck = template.read_text().replace("PLACEHOLDER_SK_DIR", str(sk))
        if kind == "C":
            deck = re.sub(r"  EwaldTolerance.*\n|  KPointsAndWeights[^}]+}\n", "", deck)
        for cutoff in [40, 94.2] if path.stem == "dimer" else [40]:
            record = dict(
                program="DFTB+ 26.1",
                geometry=path.name,
                sha256={p.name: digest(p) for p in [path, *files]},
                cutoff_bohr=cutoff,
                eV_per_Ha=HA,
                angstrom_per_bohr=BOHR,
            )
            for flag in ("No", "Yes"):
                hsd = deck.replace("Threebody = Yes", f"Threebody = {flag}").replace(
                    "= 40", f"= {cutoff}"
                )
                with TemporaryDirectory(dir=args.scratch) as tmp:
                    work = Path(tmp)
                    (work / "geo.gen").write_text(scale_gen(geometry, GEN_SCALE))
                    (work / "dftb_in.hsd").write_text(hsd)
                    out = subprocess.check_output(
                        [args.executable.resolve()], cwd=work, text=True
                    )
                    details = (work / "detailed.out").read_text()
                    if (
                        "DFTB+ release 26.1 " not in out
                        or "SCC converged" not in details
                    ):
                        raise ValueError(out)
                    resolved = (work / "dftb_pin.hsd").read_text()
                    settings = [
                        "Dispersion = DftD3",
                        "Damping = BeckeJohnson",
                        "a1 = 0.5719",
                        "a2 = 3.6017",
                        "s6 = 1",
                        "s8 = 0.5883",
                        f"Cutoff = {cutoff}",
                        f"CutoffCN = {cutoff}",
                        "SCCTolerance = 1e-11",
                    ]
                    for setting in [*settings, f"Threebody = {flag}"]:
                        if setting not in resolved:
                            raise ValueError(setting)
                    record["resolved"] = settings
                    iterations, residual = re.findall(
                        r"^\s*(\d+)\s+[-+.\dE]+\s+[-+.\dE]+\s+([-+.\dE]+)\s*$",
                        out,
                        re.M,
                    )[-1]
                    record[flag + "_scc"] = dict(
                        iterations=int(iterations), residual=float(residual)
                    )
                    tag = (work / "results.tag").read_text()
                    values = dict(
                        energy=tagged(tag, "mermin_energy", ())[0] * HA,
                        dispersion=float(
                            details.split("Dispersion energy:")[1].split()[0]
                        )
                        * HA,
                        forces=[
                            x * HA / BOHR for x in tagged(tag, "forces", (3, int(n)))
                        ],
                    )
                    if kind == "S":
                        values["stress"] = [
                            x * HA / BOHR**3 for x in tagged(tag, "stress", (3, 3))
                        ]
                    record[flag] = values
            record["difference"] = {
                k: [a - b for a, b in zip(v, record["No"][k], strict=True)]
                if isinstance(v, list)
                else v - record["No"][k]
                for k, v in record["Yes"].items()
            }
            records.append(json.dumps(record, allow_nan=False))
    args.output.write_text("\n".join(records) + "\n")


if __name__ == "__main__":
    main()
