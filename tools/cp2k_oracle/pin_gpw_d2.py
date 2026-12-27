"""Pin Quickstep D2 from independent ENERGY_FORCE runs, without modelling D2."""

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from benchmarks.periodic.adapters import NUMBER, _run, cp2k_observables


def subtract(a, b):
    if isinstance(a, list):
        return [subtract(x, y) for x, y in zip(a, b, strict=True)]
    return a - b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cp2k", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    exe = args.cp2k.resolve()
    os.environ.setdefault("CP2K_DATA_DIR", str(exe.parent.parent / "share/cp2k/data"))
    decks = {p.stem: p.read_text() for p in args.inputs.glob("*.inp")}

    controls = {
        "on": "off",
        "short": "off",
        "before": "off",
        "after": "off",
        "scale": "off",
        "wrapped": "wrapped_off",
        "water": "water_off",
        "analytic_on": "analytic_off",
    }
    if decks.keys() != controls.keys() | set(controls.values()):
        raise ValueError("Expected the complete GPW D2 deck set")
    if (
        decks["before"].replace("R_CUTOFF [bohr] 4.95", "R_CUTOFF [bohr] 5.05")
        != decks["after"]
    ):
        raise ValueError("Unmatched self-shell decks")

    def pin(name):
        deck = decks[name]
        system = SimpleNamespace(
            spin=0,
            atomic_numbers=[
                {"H": 1, "O": 8}[z]
                for z in re.findall(r"^   ([HO]) ", deck, re.MULTILINE)
            ],
        )
        kind = "Numerical" if "STRESS_TENSOR NUMERICAL" in deck else "Analytical"
        with TemporaryDirectory() as tmp:
            out = _run(
                exe,
                cwd=Path(tmp),
                args=("-i", str((args.inputs / f"{name}.inp").resolve())),
            )
        version, values = cp2k_observables(out, system, stress_kind=kind)
        if version != "2026.2":
            raise ValueError(f"Unexpected CP2K version {version}")
        final = out.split("NUMERICAL STRESS END")[-1]
        dispersion = re.findall(rf"Dispersion energy:\s+({NUMBER})", out)
        if bool(dispersion) != ("TYPE DFTD2" in deck):
            raise ValueError(f"Missing or unexpected dispersion in {name}")
        printed = [
            line.strip()
            for line in final.split("STRESS| 1/3 Trace", 1)[0].splitlines()
            if re.match(r"\s*(ENERGY\||FORCES\|\s+\d|STRESS\|\s+[xyz]\s+[-+\d])", line)
        ]
        return {
            "case": name,
            "cp2k": version,
            "printed": printed,
            "values": values,
            "dispersion_ha": dispersion[-1] if dispersion else None,
        }

    with ThreadPoolExecutor(max_workers=8) as pool:
        records = {r["case"]: r for r in pool.map(pin, sorted(decks))}
    for name, control in controls.items():
        record = records[name]
        stripped = re.sub(
            r"   &VDW_POTENTIAL.*?&END VDW_POTENTIAL\n",
            "",
            decks[name],
            flags=re.DOTALL,
        )
        if stripped != decks[control]:
            raise ValueError(f"Unmatched control for {name}")
        for other in [control] + (["before"] if name == "after" else []):
            record["minus_" + other] = {
                k: subtract(v, records[other]["values"][k])
                for k, v in record["values"].items()
            }
    with args.output.open("w") as output:
        for record in records.values():
            line = json.dumps(record, allow_nan=False)
            print(line)
            print(line, file=output)


if __name__ == "__main__":
    main()
