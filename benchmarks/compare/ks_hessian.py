"""Run both public KS Hessians against live PySCF and the 2.14.0 pins."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import atomiverse
import numpy as np
import pyscf

from benchmarks.framework.comparison import compare_values
from benchmarks.scf.bench_rks import SPEC as RKS
from benchmarks.scf.bench_uks import SPEC as UKS
from benchmarks.scf.dft import atv_adapter, pyscf_adapter


def compare(row, system, threads, repeats):
    participants = {p.id: p for p in row.participants}
    cpu = atv_adapter(row, system, participants["atv.cpu"], threads)
    oracle = pyscf_adapter(row, system, participants[row.reference], threads)
    record = {
        "system": system.id,
        "atoms": len(system.atomic_numbers),
        "spin": system.spin,
        "atomiverse": atomiverse.__version__,
        "pyscf": pyscf.__version__,
        "threads": threads,
        "model": row.model,
        "load_before": os.getloadavg(),
        "cpu_s": [],
        "oracle_s": [],
        "reference_iterations": [],
    }
    pins = None
    if system.id in {"water", "o2_triplet"}:
        directory = (
            Path(__file__).resolve().parents[2]
            / "regressions/scf"
            / row.model["method"].lower()
        )
        pins = json.loads((directory / "hessian_2.14.0.json").read_text())
    for index in range(repeats):
        start = perf_counter()
        native = cpu()
        record["cpu_s"].append(perf_counter() - start)
        start = perf_counter()
        reference = oracle()
        record["oracle_s"].append(perf_counter() - start)
        record["reference_iterations"].append(
            [
                result["metadata"]["resolved_settings"]["iterations"]
                for result in (native, reference)
            ]
        )
        actual = native["observables"]
        expected = reference["observables"]
        for check in row.checks:
            key = check.observable
            result = compare_values(actual[key], expected[key], check.atol, check.rtol)
            if not result["pass"]:
                raise ValueError((system.id, key, result))
            record[key + "_max_error"] = max(
                result["max_abs_error"], record.get(key + "_max_error", 0)
            )
        h = np.asarray(actual["hessian_ev_a2"])
        if index == 0:
            record["cpu"] = actual
            record["oracle"] = expected
            if compare_values(-h, expected["hessian_ev_a2"], 0.02, 0)["pass"]:
                raise ValueError("Wrong-sign control passed")
        if pins is not None:
            if abs(actual["energy_hartree"] - pins["energy_hartree"]) >= 1e-6:
                raise ValueError("Archived reference energy mismatch")
            for i, j, value in pins["components"]:
                if abs(h[i, j] - value) > 0.02:
                    raise ValueError((system.id, i, j, h[i, j], value))
            if system.id == "o2_triplet":
                i, j = np.indices(h.shape)
                if np.max(np.abs(h[i % 3 != j % 3])) > 0.01:
                    raise ValueError("Off-axis oxygen coupling")
    record.update(
        load_after=os.getloadavg(),
        t_s=min(record["cpu_s"]),
        t_oracle_s=min(record["oracle_s"]),
    )
    print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--system", choices=["water", "o2_triplet", "ethane", "ethyl"])
    args = parser.parse_args()
    for spec in (RKS, UKS):
        row = next(item for item in spec.rows if item.task == "hessian")
        for system in row.systems:
            if args.system in (None, system.id):
                compare(
                    row, system, args.threads, 1 if "acceptance" in system.tiers else 5
                )
