"""Compare signed Gamma H3 UKS levels, energy, forces and stress with CP2K."""

import argparse
import json
import os

from benchmarks.framework.comparison import compare_values
from benchmarks.periodic.adapters import atv_adapter
from benchmarks.periodic.bench_gpw import SPEC
from benchmarks.periodic.cases import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cuda", action="store_true", help="also check FP64 CUDA against CPU"
    )
    args = parser.parse_args()
    pins = json.loads(
        (ROOT / "regressions/gpw/pbe-family/cp2k_uks_levels.json").read_text()
    )
    threads = int(os.environ["OMP_NUM_THREADS"])
    failed = False
    rows = [row for row in SPEC.rows if row.id.startswith("gpw.h3-uks.")]
    if len(rows) != 4 or set(pins) != {row.id for row in rows}:
        raise ValueError("Expected four matched Gamma UKS cases")
    for case in rows:
        row = case.model_copy(deep=True)
        row.model["uks_levels"] = True
        pin = pins[row.id]
        if row.model["oracle_input_sha256"] != pin["original_input_sha256"]:
            raise ValueError(f"{row.id}: archived CP2K input changed")
        tolerances = {check.observable: check.atol for check in row.checks}
        tolerances.update(levels_hartree=1e-5, run_levels_hartree=1e-5)
        pin["run_levels_hartree"] = pin["levels_hartree"]
        cpu = None
        for backend in ("cpu", "cuda") if args.cuda else ("cpu",):
            participant = next(p for p in row.participants if p.id == f"atv.{backend}")
            result = atv_adapter(row, row.systems[0], participant, threads)()
            actual = result["observables"]
            checks = {
                key: compare_values(actual[key], pin[key], tol, 0)
                for key, tol in tolerances.items()
            }
            if cpu is None:
                cpu = actual
            else:
                checks.update(
                    {
                        f"cpu_{key}": compare_values(actual[key], cpu[key], 0, 1e-9)
                        for key in tolerances
                    }
                )
            failed |= any(not check["pass"] for check in checks.values())
            print(
                json.dumps(
                    {
                        "case": row.id,
                        "backend": backend,
                        "cp2k": pin["engine_version"],
                        "controls": row.model,
                        **result,
                        "checks": checks,
                    }
                ),
                flush=True,
            )
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
