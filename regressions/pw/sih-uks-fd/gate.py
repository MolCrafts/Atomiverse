"""Compare native JSON lines with fresh capture.py and capture_deck.py output."""

import json
import sys
from pathlib import Path


def errors(values, reference):
    return [value - target for value, target in zip(values, reference, strict=True)]


def main(log, oracle, cpu_log=None):
    twins = {}
    if cpu_log:
        for line in cpu_log.read_text().splitlines():
            if line.startswith('{"case":'):
                twin = json.loads(line)
                twins[twin['case']] = twin
    matrix = json.loads((oracle / "qe-h3-matrix/reference.json").read_text())
    cases = {Path(item["output"]).parent.name: item for item in matrix["cases"]
             if item["smearing"] == "fd" and item["degauss_ry"] == .02}
    for name in ["sih-uks-fd", "h3-uks-pbesol", "h3-uks-revpbe", "h3-uks-rpbe"]:
        cases[name] = json.loads((oracle / f"qe-{name}/reference.json").read_text())
    if len(cases) != 6:
        raise ValueError("Expected two magnetic H3 FD matrix entries")
    passed = True
    for line in log.read_text().splitlines():
        if not line.startswith('{"case":'):
            continue
        sample = json.loads(line)
        name = sample["case"]
        ref = cases.pop(name)
        forces = [value / 2 for row in ref["forces_ry_bohr"] for value in row]
        energy = sample["energy_ha"] - ref["energy_ry"] / 2
        force = errors(sample["forces"], forces)
        stress = errors(sample["stress"], ref["stress_voigt_ev_ang3"])
        electrons = 5 if name == "sih-uks-fd" else 3
        ok = True
        if cpu_log:
            twin = twins.pop(name)
            sample['cpu_energy_error_ha'] = sample['energy_ha'] - twin['energy_ha']
            ok &= abs(sample['cpu_energy_error_ha']) <= 1e-5
            for field, limit in [('forces', 1e-4), ('stress', 2e-3)]:
                delta = errors(sample[field], twin[field])
                sample[f'cpu_{field}_errors'] = delta
                ok &= all(abs(value) <= limit for value in delta)
        ok &= bool(sample["converged"] and ref["converged"]
                  and ref["spin_nontrivial"] and ref["entropy_nontrivial"]
                  and abs(sample["magnetization"]) > 1e-3 and sample["entropy_ry"] < -1e-5
                  and abs(sample["electrons"] - electrons) <= 1e-8
                  and abs(sample["stress_energy_ha"] - sample["energy_ha"]) <= 1e-8
                  and abs(energy) <= 1e-5 and len(stress) == 6
                  and len(force) == (6 if electrons == 5 else 9)
                  and all(abs(value) <= 1e-4 for value in force)
                  and all(abs(value) <= 2e-3 for value in stress))
        print(json.dumps(dict(sample, passed=ok, energy_error_ha=energy,
                              force_errors_ha_bohr=force, stress_errors_ev_ang3=stress,
                              output_sha256=ref["output_sha256"]), allow_nan=False))
        passed &= ok
    return int(not passed or bool(cases) or bool(twins))


if __name__ == "__main__":
    raise SystemExit(main(*map(Path, sys.argv[1:])))
