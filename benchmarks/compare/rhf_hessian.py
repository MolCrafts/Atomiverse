"""Alternate public RHF Hessian solves and check every entry against PySCF."""

import argparse
import json
import os
from time import perf_counter

import pyscf

from benchmarks.framework.comparison import compare_values
from benchmarks.scf import hf
from benchmarks.scf.bench_rhf_hessian import SPEC


def compare(row, system, threads, repeat):
    participants = {p.id: p for p in row.participants}
    cpu = hf.atv_adapter(row, system, participants["atv.cpu"], threads)
    oracle = hf.pyscf_adapter(row, system, participants[row.reference], threads)
    case = dict(
        system=system.id,
        atoms=len(system.atomic_numbers),
        threads=threads,
        pyscf=pyscf.__version__,
        model=row.model,
        load_before=os.getloadavg(),
    )
    times = []
    for index in range(repeat):
        start = perf_counter()
        native = cpu()
        middle = perf_counter()
        reference = oracle()
        times.append((middle - start, perf_counter() - middle))
        errors = {}
        for check in row.checks:
            key = check.observable
            result = compare_values(
                native["observables"][key],
                reference["observables"][key],
                check.atol,
                check.rtol,
            )
            if not result["pass"]:
                raise ValueError((system.id, key, result))
            errors[key] = result["max_abs_error"]
        print(
            json.dumps(
                dict(
                    case,
                    run=index + 1,
                    cpu_s=times[-1][0],
                    oracle_s=times[-1][1],
                    cpu=native["metadata"]["resolved_settings"],
                    oracle=reference["metadata"]["resolved_settings"],
                    max_abs_error=errors,
                ),
                allow_nan=False,
            ),
            flush=True,
        )
    cpu_times, oracle_times = zip(*times)
    print(
        json.dumps(
            dict(
                case,
                load_after=os.getloadavg(),
                t_s=min(cpu_times),
                t_oracle_s=min(oracle_times),
            ),
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    cases = {system.id: (row, system) for row in SPEC.rows for system in row.systems}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=cases, default="water_chain8")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if args.repeat < 1 or args.threads < 1:
        parser.error("--repeat and --threads must be positive")
    compare(*cases[args.system], args.threads, args.repeat)
