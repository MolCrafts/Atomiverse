"""Run real QE and retain H3 spin/smearing energy, forces and stress.

This file only launches the independent engine and parses its printed output.
The three widths probe a nonzero-spin, nonzero-entropy test envelope; a
collapsed magnetization remains recorded and cannot qualify that envelope.
"""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def last_number(pattern, text):
    values = re.findall(pattern, text, flags=re.MULTILINE)
    return float(values[-1].replace("D", "E")) if values else None


def parse(text):
    stress_blocks = re.findall(
        r"total\s+stress\s+\(Ry/bohr\*\*3\).*\n([^\n]+)\n([^\n]+)\n([^\n]+)",
        text,
    )
    tensor = None
    if stress_blocks:
        tensor = [[float(v) for v in row.split()[:3]] for row in stress_blocks[-1]]
    force_blocks = re.findall(
        r"Forces acting on atoms[^\n]*\n(.*?)(?:\n\s*The |Total force|Computing stress)",
        text,
        flags=re.DOTALL,
    )
    forces = []
    if force_blocks:
        rows = re.findall(
            r"atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*([-+\d.Ee]+)\s+([-+\d.Ee]+)\s+([-+\d.Ee]+)",
            force_blocks[-1],
        )
        for expected, (atom, *components) in enumerate(rows, start=1):
            if int(atom) != expected:
                raise ValueError("Missing or unordered QE total force row")
            forces.append([float(value) for value in components])
    result = {
        "engine": next(
            (line.strip() for line in text.splitlines() if "Program PWSCF" in line),
            None,
        ),
        "converged": "convergence has been achieved" in text and "JOB DONE." in text,
        "energy_ry": last_number(r"^!\s+total energy\s*=\s*([-+\d.Ee]+)", text),
        "magnetization_e": last_number(r"total magnetization\s*=\s*([-+\d.Ee]+)", text),
        "entropy_energy_ry": last_number(
            r"smearing contrib\.\s*\(-TS\)\s*=\s*([-+\d.Ee]+)", text
        ),
        "stress_tensor_ry_bohr3": tensor,
        "forces_ry_bohr": forces,
    }
    if tensor:
        conversion = 13.605693122994 * 1.8897261245650618**3
        pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
        result["stress_voigt_ev_ang3"] = [tensor[i][j] * conversion for i, j in pairs]
    result["spin_nontrivial"] = (
        result["magnetization_e"] is not None and abs(result["magnetization_e"]) > 1e-3
    )
    result["entropy_nontrivial"] = (
        result["entropy_energy_ry"] is not None
        and abs(result["entropy_energy_ry"]) > 1e-5
    )
    return result


def capture_mp1(binary, deck, out, timeout):
    out.mkdir(parents=True)
    contents = deck.read_text()
    potential = deck.parent / contents.split('ATOMIC_SPECIES\n')[1].split()[2]
    shutil.copy2(potential, out)
    shutil.copy2(deck, out / 'case.in')
    log = out / 'qe.out'
    with log.open('w') as stream:
        subprocess.run([str(binary), '-in', 'case.in'], cwd=out, check=True,
                       stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
    text = log.read_text()
    data = parse(text)
    tensor = data['stress_tensor_ry_bohr3']
    forces = data['forces_ry_bohr']
    nat = int(re.search(r'\bnat=(\d+)', contents)[1])
    if (not re.search(r'Program PWSCF\s+v\.\s*7\.6\s', data['engine'] or '')
            or 'Methfessel-Paxton smearing' not in text
            or not data['converged'] or len(forces) != nat or not tensor
            or any(len(row) != 3 for row in tensor + forces)
            or not all(value is not None and math.isfinite(value) for value in
                       [data['energy_ry'], data['entropy_energy_ry'],
                        *(v for row in tensor + forces for v in row)])):
        raise ValueError(f'Incomplete QE 7.6 MP1 result: {deck}')
    data.update(case=deck.stem, input_sha256=sha(deck), output_sha256=sha(log),
                potential_sha256=sha(potential))
    print(json.dumps(data, allow_nan=False, sort_keys=True))


def capture_deck(args, deck):
    folder = args.out / deck.stem
    folder.mkdir(parents=True, exist_ok=False)
    text = deck.read_text()
    nat = int(re.search(r'\bnat\s*=\s*(\d+)', text).group(1))
    bands = int(re.search(r'\bnbnd\s*=\s*(\d+)', text).group(1))
    shutil.copy(deck, folder / 'input.in')
    potentials = {}
    for potential in args.potential:
        shutil.copy(potential, folder / potential.name)
        potentials[potential.name] = sha(potential)
    binary = args.binary.resolve()
    if args.seed:
        restart = folder / 'scratch' / 'empty.save'
        restart.mkdir(parents=True)
        shutil.copy(args.seed, restart / args.seed.name)
    log = folder / 'pw.out'
    with log.open('w') as output:
        subprocess.run([binary, '-in', 'input.in'], cwd=folder, stdout=output,
                       stderr=subprocess.STDOUT, timeout=args.timeout, check=True)
    result = parse(log.read_text())
    if args.seed:
        result['seed_sha256'] = sha(args.seed)
    if not (result['converged'] and re.search(r'\bv\.7\.6\b', result['engine'] or '')
            and result['energy_ry'] is not None and len(result['forces_ry_bohr']) == nat
            and result['stress_tensor_ry_bohr3'] and result['magnetization_e'] is not None):
        raise ValueError(f'{deck}: incomplete QE 7.6 SCF')
    xml, = folder.glob('scratch/*.save/data-file-schema.xml')
    output = ET.parse(xml).find('./output')
    structure = output.find('band_structure')
    grid = output.find('basis_set/fft_grid')
    fft = [int(grid.get(f'nr{i}')) for i in (1, 2, 3)]
    lattice = output.find('atomic_structure')
    alat = float(lattice.get('alat'))
    cell = [list(map(float, v.text.split())) for v in lattice.find('cell')]
    populations = [0., 0.]
    states = []
    for state in structure.findall('ks_energies'):
        weight = float(state.find('k_point').get('weight'))
        occupations = list(map(float, state.findtext('occupations').split()))
        levels = list(map(float, state.findtext('eigenvalues').split()))
        if (len(levels) != 2 * bands or len(occupations) != len(levels)
                or not all(map(math.isfinite, levels + occupations)) or not weight > 0):
            raise ValueError(f'{deck}: incomplete collinear spectrum')
        for spin in range(2):
            populations[spin] += weight * math.fsum(occupations[spin*bands:(spin+1)*bands])
        # QE XML k vectors are in 2 pi / alat, cell vectors in Bohr.
        k = list(map(float, state.findtext('k_point').split()))
        crystal = [math.fsum(x*y for x, y in zip(k, v, strict=True)) / alat for v in cell]
        states.append({"weight": weight, "occupations": occupations,
                       "eigenvalues_ha": levels,
                       "crystal": crystal, "npw": int(state.findtext('npw'))})
    fixed = re.search(r'\btot_magnetization\s*=\s*([-+.\d]+)', text)
    explicit = "occupations='from_input'" in text
    if explicit:
        supplied = list(map(float, text.split('\nOCCUPATIONS\n')[1].split()))
        if len(states) != 1 or supplied != states[0]['occupations']:
            raise ValueError(f'{deck}: incorrect fixed spin occupations')
    spin = populations[0] - populations[1]
    if (not states or abs(sum(populations) - float(structure.findtext('nelec'))) > 1e-7
            or abs(spin - result['magnetization_e']) > .0051
            or (fixed and abs(spin - float(fixed.group(1))) > 1e-8)
            or (not fixed and not explicit and (structure.find('two_fermi_energies') is not None
                               or result['entropy_energy_ry'] is None))):
        raise ValueError(f'{deck}: inconsistent spin constraint {populations}')
    result.update(case=deck.stem, populations=populations, states=states, fft=fft,
                  energy_ha=result['energy_ry'] / 2,
                  forces_ha_bohr=[[value / 2 for value in row] for row in result['forces_ry_bohr']],
                  input_sha256=sha(deck), output_sha256=sha(log), xml_sha256=sha(xml),
                  binary=binary.name, binary_sha256=sha(binary), potentials=potentials)
    record = json.dumps(result, allow_nan=False)
    (folder / 'pin.json').write_text(record + '\n')
    print(record, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument('--mp1-deck', type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument('--deck', type=Path, nargs='+')
    parser.add_argument('--potential', type=Path, action='append', default=[])
    parser.add_argument('--seed', type=Path, help='QE empty-spin charge density for startingpot=file')
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--parse-existing", action="store_true")
    parser.add_argument(
        "--matrix",
        action="store_true",
        help="Capture LSDA/PBE and all three declared smearing kinds",
    )
    parser.add_argument(
        "--mp-probe",
        action="store_true",
        help="Probe MP1 at 0.04/0.12 Ry with both functionals",
    )
    args = parser.parse_args()
    if args.mp1_deck:
        return capture_mp1(args.binary, args.mp1_deck, args.out, args.timeout)
    if args.deck:
        if not args.potential or args.matrix or args.mp_probe or args.parse_existing:
            parser.error('--deck requires --potential and a fresh standalone capture')
        for deck in args.deck:
            capture_deck(args, deck)
        return
    if args.matrix and args.mp_probe:
        parser.error("--matrix and --mp-probe are separate captures")
    if args.parse_existing:
        original = args.out / "reference.json"
        report = json.loads(original.read_text())
        report["original_capture_reference_sha256"] = sha(original)
        report["parser_sha256"] = sha(__file__)
        report["reparsed_utc"] = datetime.now(UTC).isoformat()
        for item in report["cases"]:
            log = args.out / item["output"]
            if sha(log) != item["output_sha256"]:
                raise ValueError("Original oracle output changed before reparsing")
            item.update(parse(log.read_text()))
            item["accepted_external_output"] = (
                item["exit_code"] == 0
                and item["converged"]
                and item["energy_ry"] is not None
                and item["stress_tensor_ry_bohr3"] is not None
                and len(item["forces_ry_bohr"]) == 3
                and all(
                    math.isfinite(v)
                    for row in item["stress_tensor_ry_bohr3"]
                    for v in row
                )
                and all(math.isfinite(v) for row in item["forces_ry_bohr"] for v in row)
            )
        (args.out / "reference-parsed.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        return int(not all(c["accepted_external_output"] for c in report["cases"]))
    args.out.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parent
    binary = args.binary.resolve()
    template = (source / "h3.in").read_text()
    published = Path(
        "/software/sse2/el9_epyc9005/easybuild/prefix/software/CP2K/2026.2-gmpflf-2026.03/share/cp2k/data/GTH_POTENTIALS"
    )
    report = {
        "scope": "Actual QE spin-smearing energy/full-stress oracle capture; no native qualification implied",
        "utc": datetime.now(UTC).isoformat(),
        "command": sys.argv,
        "binary": str(binary),
        "binary_sha256": sha(binary),
        "script_sha256": sha(__file__),
        "input_template_sha256": sha(source / "h3.in"),
        "potential_sha256": sha(source / "H_GTH_PBE_q1.gth"),
        "published_potential_source": str(published),
        "published_potential_source_sha256": sha(published)
        if published.exists()
        else None,
        "environment": {
            key: os.environ.get(key)
            for key in [
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "SLURM_JOB_ID",
                "SLURM_JOB_NODELIST",
            ]
        },
        "bounds_fixed_before_native_comparison": {
            "energy_ha": 1e-5,
            "each_stress_ev_ang3": 2e-3,
        },
        "stress_convention": "compressive positive; physical Cartesian tensor; Voigt xx,yy,zz,xy,xz,yz",
        "cases": [],
    }
    failed = False
    cases = (
        [
            (xc, name, smear, width)
            for xc in ["LSDA", "PBE"]
            for name, smear, width in [
                ("fd", "fermi-dirac", 0.02),
                ("gaussian", "gaussian", 0.04),
                ("mp1", "methfessel-paxton", 0.02),
            ]
        ]
        if args.matrix
        else [("PBE", "fd", "fermi-dirac", w) for w in [0.12, 0.04, 0.02]]
    )
    if args.mp_probe:
        cases = [
            (xc, "mp1", "methfessel-paxton", w)
            for xc in ["LSDA", "PBE"]
            for w in [0.04, 0.12]
        ]
    for xc, name, smear, width in cases:
        case_id = (
            f"{xc.lower()}-{name}-{width:.2f}"
            if args.matrix or args.mp_probe
            else f"fd-{width:.2f}"
        )
        work = args.out / case_id
        work.mkdir()
        inp = work / "h3.in"
        functional = "SLA+VWN+NOGX+NOGC" if xc == "LSDA" else "PBE"
        inp.write_text(
            template.replace("degauss=0.12", f"degauss={width:.2f}")
            .replace("input_dft='PBE'", f"input_dft='{functional}'")
            .replace("smearing='fermi-dirac'", f"smearing='{smear}'")
        )
        shutil.copyfile(source / "H_GTH_PBE_q1.gth", work / "H_GTH_PBE_q1.gth")
        command = [str(binary), "-in", "h3.in"]
        log = work / "qe.out"
        try:
            with log.open("w") as stream:
                proc = subprocess.run(
                    command,
                    cwd=work,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    timeout=args.timeout,
                    check=False,
                )
            data = parse(log.read_text())
            data.update(
                xc=xc,
                input_dft=functional,
                smearing=name,
                degauss_ry=width,
                command=command,
                exit_code=proc.returncode,
                input_sha256=sha(inp),
                output_sha256=sha(log),
                output=str(log.relative_to(args.out)),
            )
            data["accepted_external_output"] = (
                proc.returncode == 0
                and data["converged"]
                and data["energy_ry"] is not None
                and data["stress_tensor_ry_bohr3"] is not None
                and len(data["forces_ry_bohr"]) == 3
                and all(
                    math.isfinite(v)
                    for row in data["stress_tensor_ry_bohr3"]
                    for v in row
                )
                and all(math.isfinite(v) for row in data["forces_ry_bohr"] for v in row)
            )
        except (OSError, ValueError, IndexError, subprocess.SubprocessError) as exc:
            data = {
                "xc": xc,
                "smearing": name,
                "case_id": case_id,
                "degauss_ry": width,
                "accepted_external_output": False,
                "error": str(exc),
            }
        report["cases"].append(data)
        failed |= not data["accepted_external_output"]
        (args.out / "reference.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(json.dumps(data, allow_nan=False), flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
