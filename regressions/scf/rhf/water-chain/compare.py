"""Compare independent observations before considering any replacement pin."""

import json
import sys
from itertools import permutations, product
from pathlib import Path

import numpy as np
from check import check_forces, observations


def compare(reference, other):
    result = {}
    passed = check_forces(reference, np.asarray(other["forces_au"]), result)
    energy = reference["energy_ha"]
    result["energy_error"] = abs(energy - other["energy_ha"])
    result["passed"] = bool(
        passed and result["energy_error"] <= min(1e-8, abs(energy) * 1e-9)
    )
    return result


def check_fixed_density(pin, case):
    """Compare the same determinant with one and eight derivative J/K threads."""
    mode, threads = case["mode"], case["threads"]
    if (
        case["cached"] != (mode == "cached")
        or case["group"] != ("C1" if "width" in case else "C2v")
        or case.get("derivative_screening") != 1e-20
        or case["physical_commutator"] >= pin["commutator_tol"]
        or case["alternate_jk_threads"] != (8 if threads == 1 else 1)
        or not 2 <= len(case["history"]) <= pin["max_cycle"]
        or not case["history"][-1].get("canonical_check")
        or any(
            step["delta"] >= pin["tol"]
            or step["density"] >= pin["density_tol"]
            or step["commutator"] >= pin["commutator_tol"]
            for step in case["history"][-2:]
        )
    ):
        raise ValueError(f"Inconsistent diagnostics for {mode}, {threads} threads")
    result = dict(mode=mode, threads=threads)
    result["passed"] = bool(
        check_forces(case, np.asarray(case["alternate_jk_au"]), result)
    )
    for name in ("translated_core", "primitive_core"):
        differences = {}
        stable = check_forces(case, np.asarray(case[name + "_au"]), differences)
        result[name] = dict(differences, passed=bool(stable))
        result["passed"] &= bool(stable)
    return result


if __name__ == "__main__":
    directory = Path(__file__).parent
    archive = observations(directory / "pyscf.jsonl")
    raw = observations(Path(sys.argv[1]))
    study = observations(Path(sys.argv[2]), True)
    modes = list(product(("cached", "direct"), (1, 8)))
    inputs = observations(directory / "inputs.jsonl")
    if (
        raw.keys() != inputs.keys()
        or archive.keys() != inputs.keys()
        or study.keys() != {key + mode for key in inputs for mode in modes}
    ):
        sys.exit("Incomplete or unexpected observations")
    passed = True
    for key, pin in archive.items():
        replay = raw[key]
        summary = {"case": key, "pyscf": pin["pyscf"]}
        summary["raw"] = replay.get("error") or compare(pin, replay)
        runs = {mode: study[key + mode] for mode in modes}
        failures = {str(k): v["error"] for k, v in runs.items() if "error" in v}
        summary["failures"] = failures
        valid = {k: v for k, v in runs.items() if "error" not in v}
        fixed_density = []
        for case in valid.values():
            fixed_density.append(check_fixed_density(pin, case))
        summary["fixed_density"] = fixed_density
        pairs = [
            dict(left=a, right=b, **compare(valid[a], valid[b]))
            for a, b in permutations(valid, 2)
        ]
        summary["worst"] = max(
            pairs, key=lambda pair: pair["max_relative"], default=None
        )
        summary["agreement"] = not failures and all(
            pair["passed"] for pair in pairs + fixed_density
        )
        passed &= summary["agreement"]
        print(json.dumps(summary, allow_nan=False))
    sys.exit(int(not passed))
