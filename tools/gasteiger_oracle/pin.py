"""Capture AmberTools GAS typing and six-decimal charges in input order."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def mol2_atoms(path):
    section = path.read_text().split("@<TRIPOS>ATOM\n")[1].split("@<TRIPOS>")[0]
    return [line.split() for line in section.splitlines() if line.strip()]


def run_antechamber(case, work, executable="antechamber"):
    command = [
        executable, "-i", "input.mol2", "-fi", "mol2", "-o", "gas.mol2",
        "-fo", "mol2", "-c", "gas", "-nc", str(case["charge"]), "-eq", "0",
        "-pf", "n", "-s", "2",
    ]
    source = work / "input.mol2"
    source.write_text(case["input_mol2"])
    subprocess.run(command, cwd=work, check=True)
    ac = work / "ANTECHAMBER_GAS_AT.AC"
    final = work / "gas.mol2"
    typed = [s.split() for s in ac.read_text().splitlines() if s.startswith("ATOM")]
    atoms = []
    for row, gas, result in zip(mol2_atoms(source), typed, mol2_atoms(final), strict=True):
        if row[:2] != gas[1:3] or row[:2] != result[:2]:
            raise ValueError(f"atom identity changed: {row}, {gas}, {result}")
        atoms.append(dict(id=int(row[0]), name=row[1], gas=gas[-1], charge_e=result[8]))
    if len(atoms) != len(case["atoms"]):
        raise ValueError("graph atom count mismatch")
    return command, atoms


def pin(name, case, output, provenance):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        command, atoms = run_antechamber(case, work)
        dest = output / name
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work / "input.mol2", dest / "input.mol2")
        for path in ("ANTECHAMBER_GAS_AT.AC", "gas.mol2"):
            lines = (work / path).read_text().splitlines()
            (dest / path).write_text("\n".join(line.rstrip() for line in lines).rstrip() + "\n")
        record = dict(**provenance, command=command, net_charge=case["charge"], atoms=atoms)
        (dest / "pin.json").write_text(json.dumps(record, indent=2) + "\n")
        print(name, json.dumps(record))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--systems", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    systems = json.loads(args.systems.read_text())["systems"]
    home = Path(os.environ["AMBERHOME"])
    if not (home / "bin/antechamber").samefile(shutil.which("antechamber")):
        raise ValueError("antechamber must come from AMBERHOME")
    metadata, = (home / "conda-meta").glob("ambertools-*.json")
    package = json.loads(metadata.read_text())
    provenance = {key: package[key] for key in ("name", "version", "build")}
    provenance["sha256"] = {
        name: hashlib.sha256((home / "dat/antechamber" / name).read_bytes()).hexdigest()
        for name in ("ATOMTYPE_GAS.DEF", "GASPARM.DAT")
    }
    with ThreadPoolExecutor() as pool:
        list(pool.map(lambda name: pin(name, systems[name], args.output, provenance), args.cases))
