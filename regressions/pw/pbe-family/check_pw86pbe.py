"""Check the four fresh QE captures and time complete periodic participants."""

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


def sample(run, pattern):
    log = StringIO()
    with redirect_stderr(log):
        start = perf_counter()
        result = run()
        elapsed = perf_counter() - start
    iterations = int(re.findall(pattern, log.getvalue())[-1])
    return result["observables"], elapsed, iterations


def main():
    pins = json.loads(Path(sys.argv[1]).read_text())
    threads = int(os.environ["OMP_NUM_THREADS"])
    rows = {row.id: row for row in SPEC.rows}
    failures = []
    for system in ("si2-rks", "h3-uks"):
        energies = {}
        for xc in ("pbe", "pw86pbe"):
            row = rows[f"pw.{system}.{xc}"]
            pin = pins[f"{system}-{xc}"]
            if pin["threads"] != threads or pin["ranks"] != 1:
                raise ValueError("Inconsistent capture parallelism")
            participants = {p.id: p for p in row.participants}
            cpu = atv_adapter(row, row.systems[0], participants["atv.cpu"], threads)
            qe = oracle_adapter(row, row.systems[0], participants["qe.cpu"], threads)
            times = {"cpu": [], "qe": []}
            for repeat in range(4 if xc == "pw86pbe" else 1):
                reference, tq, iq = sample(qe, r"convergence has been achieved in\s+(\d+)")
                native, tc, ic = sample(cpu, r"ATV_PW_ITERATIONS (\d+)")
                delta = {}
                for check in row.checks:
                    key = check.observable
                    for actual, target in ((reference, pin), (native, reference)):
                        result = compare_values(actual[key], target[key], check.atol, 0)
                        if not result["pass"]:
                            failures.append((row.id, repeat, key, result))
                    delta[key] = result["max_abs_error"]
                print(json.dumps(dict(case=row.id, repeat=repeat, errors=delta,
                                      native=native, cpu_s=tc, qe_s=tq,
                                      cpu_iterations=ic, qe_iterations=iq)), flush=True)
                if repeat:
                    times["cpu"].append(tc)
                    times["qe"].append(tq)
                energies[xc] = native["energy_hartree"]
            if xc == "pw86pbe":
                tc, tq = median(times["cpu"]), median(times["qe"])
                speed = (f"{tq/tc:.2f}x faster than" if tq >= tc
                         else f"{tc/tq:.2f}x slower than")
                print(json.dumps(dict(case=row.id, cpu_median_s=tc, qe_median_s=tq,
                                      speed=f"{speed} QE", ranks=1, threads=threads)))
        expected = (pins[f"{system}-pw86pbe"]["energy_hartree"]
                    - pins[f"{system}-pbe"]["energy_hartree"])
        actual = energies["pw86pbe"] - energies["pbe"]
        print(json.dumps(dict(system=system, qe_delta_ha=expected, cpu_delta_ha=actual)))
        if abs(expected) <= 2e-5 or actual * expected <= 0 or abs(actual - expected) > 2e-5:
            failures.append((system, "PW86PBE minus PBE"))
    if failures:
        raise SystemExit(f"Failed gates: {failures}")


if __name__ == "__main__":
    main()
