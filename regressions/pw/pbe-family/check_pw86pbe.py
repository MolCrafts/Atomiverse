"""Check fresh QE captures and time complete CPU and optional CUDA participants."""

import argparse
from contextlib import redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
import re
from statistics import median
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from benchmarks.framework.comparison import compare_values
from benchmarks.periodic.adapters import atv_adapter, oracle_adapter
from benchmarks.periodic.bench_pw import SPEC


def sample(run, pattern, spin):
    log = StringIO()
    with redirect_stderr(log):
        start = perf_counter()
        try:
            result = run()
        except Exception:
            print(log.getvalue(), file=sys.__stderr__)
            raise
        elapsed = perf_counter() - start
    iterations = int(re.findall(pattern, log.getvalue())[-1])
    if spin is not None:
        match = re.search(r"ATV_PW_DERIVATIVES (\d+) (\d+) (\d+) (\d+)", log.getvalue())
        if not match or match.groups()[:2] != ("1", "0") or (spin and match.groups()[2:] != ("2", "1")):
            raise ValueError(f"Expected analytic stress and joint UKS fill, got {match}")
    return result["observables"], elapsed, iterations


def speed(elapsed, reference, name):
    if elapsed <= reference:
        return f"{reference / elapsed:.2f}x faster than {name}"
    return f"{elapsed / reference:.2f}x slower than {name}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pins", type=Path)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    pins = json.loads(args.pins.read_text())
    threads = int(os.environ["OMP_NUM_THREADS"])
    rows = {row.id: row for row in SPEC.rows}
    failures = []
    backends = ["cpu", "cuda"] if args.cuda else ["cpu"]
    for system in ("si2-rks", "h3-uks"):
        energies = {backend: {} for backend in backends}
        for xc in ("pbe", "pw86pbe"):
            row = rows[f"pw.{system}.{xc}"]
            pin = pins[f"{system}-{xc}"]
            if pin["threads"] != threads or pin["ranks"] != 1:
                raise ValueError("Inconsistent capture parallelism")
            participants = {p.id: p for p in row.participants}
            runs = {"qe": oracle_adapter(row, row.systems[0], participants["qe.cpu"], threads)}
            for backend in backends:
                runs[backend] = atv_adapter(
                    row, row.systems[0], participants[f"atv.{backend}"], threads
                )
            times = {name: [] for name in runs}
            for repeat in range(4 if xc == "pw86pbe" else 1):
                values = {"pin": pin}
                for name, run in runs.items():
                    pattern = (r"convergence has been achieved in\s+(\d+)"
                               if name == "qe" else r"ATV_PW_ITERATIONS (\d+)")
                    actual, elapsed, iterations = sample(
                        run, pattern, None if name == "qe" else system.endswith("uks")
                    )
                    values[name] = actual
                    if repeat:
                        times[name].append(elapsed)
                    if name != "qe":
                        energies[name][xc] = actual["energy_hartree"]
                    targets = {"qe": ["pin"], "cpu": ["qe"], "cuda": ["qe", "cpu"]}
                    errors = {}
                    for target in targets[name]:
                        errors[target] = {}
                        for check in row.checks:
                            key = check.observable
                            result = compare_values(actual[key], values[target][key], check.atol, 0)
                            if not result["pass"]:
                                failures.append((row.id, repeat, name, target, key, result))
                            errors[target][key] = result["max_abs_error"]
                    print(json.dumps(dict(case=row.id, repeat=repeat, backend=name,
                                          errors=errors, values=actual, t_s=elapsed,
                                          iterations=iterations)), flush=True)
            if xc == "pw86pbe":
                medians = {name: median(samples) for name, samples in times.items()}
                speeds = {name: speed(medians[name], medians["qe"], "QE") for name in backends}
                if args.cuda:
                    speeds["cuda_vs_cpu"] = speed(medians["cuda"], medians["cpu"], "CPU")
                print(json.dumps(dict(case=row.id, median_s=medians, speed=speeds,
                                      ranks=1, threads=threads,
                                      openblas_threads=os.environ.get("OPENBLAS_NUM_THREADS"))))
        expected = (pins[f"{system}-pw86pbe"]["energy_hartree"]
                    - pins[f"{system}-pbe"]["energy_hartree"])
        for name, energy in energies.items():
            actual = energy["pw86pbe"] - energy["pbe"]
            print(json.dumps(dict(system=system, backend=name, qe_delta_ha=expected,
                                  delta_ha=actual)))
            if expected >= -2e-5 or actual >= 0 or abs(actual - expected) > 2e-5:
                failures.append((system, name, "PW86PBE minus PBE"))
    if failures:
        raise SystemExit(f"Failed gates: {failures}")


if __name__ == "__main__":
    main()
