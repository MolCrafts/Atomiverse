"""Compare independent observations before considering any replacement pin."""

import json
import sys
from itertools import permutations, product
from pathlib import Path

import numpy as np
from check import check_forces


def observations(path, study=False):
    keys = {}
    for line in path.read_text().splitlines():
        case = json.loads(line)
        json.dumps(case, allow_nan=False)
        key = (case["waters"], case.get("width"))
        if study:
            key += (case["mode"], case["threads"])
        if key in keys:
            raise ValueError(f"Duplicate observation {key}")
        keys[key] = case
    return keys


def compare(reference, other):
    result = {}
    passed = check_forces(reference, np.asarray(other["forces_au"]), result)
    energy = reference["energy_ha"]
    result["energy_error"] = abs(energy - other["energy_ha"])
    result["passed"] = bool(
        passed and result["energy_error"] <= min(1e-8, abs(energy) * 1e-9)
    )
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
        for (mode, threads), case in valid.items():
            if (
                case["cached"] != (mode == "cached")
                or case["group"] != ("C1" if "width" in case else "C2v")
                or case["physical_commutator"] >= pin["commutator_tol"]
            ):
                raise ValueError(
                    f"Inconsistent diagnostics for {key}, {mode}, {threads}"
                )
        pairs = [
            dict(left=a, right=b, **compare(valid[a], valid[b]))
            for a, b in permutations(valid, 2)
        ]
        summary["worst"] = max(
            pairs, key=lambda pair: pair["max_relative"], default=None
        )
        summary["agreement"] = not failures and all(pair["passed"] for pair in pairs)
        passed &= summary["agreement"]
        print(json.dumps(summary, allow_nan=False))
    sys.exit(int(not passed))
