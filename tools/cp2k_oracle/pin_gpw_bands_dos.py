"""Print CP2K Quickstep ENERGY, BAND_STRUCTURE and total DOS records as JSON."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.periodic.adapters import NUMBER, TRIPLE, _number, _required

ARCHIVE = (
    "gpw-bands-si.inp",
    "gpw-bands-uks/si_uks_bands.inp",
    "gpw-bands-metallic/na_bcc_smear_bands.inp",
    "gpw-dos-si/si_gpw_dos.inp",
    "gpw-dos-uks/si_gpw_dos_uks.inp",
    "gpw-dos-metallic/na_bcc_fd_dos.inp",
)


def parse_bands(text, spins):
    header = _required(r"(\d+) k-points, (\d+) bands", text, "band dimensions")
    nk, nb = map(int, header.groups())
    rows = []
    lines = iter(text.splitlines())
    for line in lines:
        if not re.match(r"^#\s+Point ", line):
            continue
        point, _, spin, *coords = line.split()[2:]
        index = int(point), int(spin.rstrip(":"))
        if index != (len(rows) // spins + 1, len(rows) % spins + 1):
            raise ValueError(f"Unexpected point or spin {index}")
        if "Energy [eV]" not in next(lines, "") or len(coords) != 4:
            raise ValueError("Expected fractional coordinates, weight and eV bands")
        energies, occupations = [], []
        for band in range(1, nb + 1):
            number, energy, occupation = next(lines, "").split()
            if int(number) != band:
                raise ValueError("Incomplete band sequence")
            energies.append(_number(energy))
            occupations.append(_number(occupation))
        rows.append(
            {
                "k": list(map(float, coords[:3])),
                "spin": index[1],
                "energy_ev": energies,
                "occupation": occupations,
            }
        )
    if len(rows) != nk * spins:
        raise ValueError("Incomplete path")
    return rows


def pin(cp2k, inputs, name):
    deck = (inputs / name).read_text()
    # CP2K 2026.2 no longer accepts the unrelated DFT/PRINT/PDOS section.
    total_only = re.sub(r"      &PDOS\n.*?      &END PDOS\n", "", deck, flags=re.DOTALL)
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "input.inp").write_text(total_only)
        proc = subprocess.run(
            [cp2k, "-i", "input.inp", "-o", "output"],
            cwd=work,
            check=False,
            stdout=subprocess.PIPE,
            text=True,
        )
        out = (work / "output").read_text()
        if proc.returncode or "PROGRAM ENDED AT" not in out:
            raise RuntimeError(f"{name}: {out[-1500:]} {proc.stdout[-500:]}")
        version = _required(
            r"CP2K\| version string:\s+CP2K version\s+(\S+)", out, "version"
        )
        revision = _required(r"source code revision number:\s+(\S+)", out, "revision")
        steps = _required(r"SCF run converged in\s+(\d+) steps", out, "convergence")
        energy = _required(
            rf"ENERGY\| Total FORCE_EVAL .*?\[hartree\]\s+({NUMBER})", out, "energy"
        )
        mesh = re.findall(
            rf"^ BRILLOUIN\|[ \t]+\d+[ \t]+({NUMBER})[ \t]+{TRIPLE}[ \t]*$",
            out,
            re.MULTILINE,
        )
        if not mesh:
            raise ValueError(f"{name}: missing SCF mesh")
        record = {
            "input": name,
            "sha256": hashlib.sha256(total_only.encode()).hexdigest(),
            "cp2k": version[1],
            "revision": revision[1],
            "removed_pdos": total_only != deck,
            "steps": int(steps[1]),
            "energy_ha": _number(energy[1]),
            "weight_kfrac": [list(map(_number, row)) for row in mesh],
        }
        if "&SMEAR" in deck:
            fermi = _required(rf"Fermi energy:\s+({NUMBER})", out, "Fermi energy")
            record["fermi_ha"] = _number(fermi[1])
        spins = 2 if re.search(r"^\s*(UKS|LSD)\b", deck, re.MULTILINE) else 1
        if "&BAND_STRUCTURE" in deck:
            file = _required(r"^\s*FILE_NAME\s+(\S+)", total_only, "band file")
            record["bands"] = parse_bands((work / file[1]).read_text(), spins)
        if "&DOS" in deck:
            (path,) = work.glob("*.dos")
            rows = [
                list(map(_number, line.split()))
                for line in path.read_text().splitlines()
                if line.strip() and not line.startswith("#")
            ]
            if not rows or any(len(row) != 1 + 2 * spins for row in rows):
                raise ValueError(f"{name}: incomplete DOS")
            record["dos_ha_density_occupation"] = rows
        return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cp2k", default="cp2k.psmp")
    parser.add_argument(
        "--inputs", type=Path, default=Path(__file__).with_name("inputs")
    )
    args = parser.parse_args()
    names = [
        *ARCHIVE,
        *(
            str(p.relative_to(args.inputs))
            for p in sorted((args.inputs / "gpw-spectra").glob("*.inp"))
        ),
    ]
    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(lambda name: pin(args.cp2k, args.inputs, name), names))
    # Keep one printed k/spin row per line so a changed level is easy to locate.
    print("[")
    for index, record in enumerate(records):
        if index:
            print(",")
        print("  {")
        fields = []
        for key, value in record.items():
            if isinstance(value, list):
                rows = ",\n      ".join(
                    json.dumps(row, allow_nan=False) for row in value
                )
                encoded = "[\n      " + rows + "\n    ]"
            else:
                encoded = json.dumps(value, allow_nan=False)
            fields.append(f'    "{key}": {encoded}')
        print(",\n".join(fields))
        print("  }", end="")
    print("\n]")
