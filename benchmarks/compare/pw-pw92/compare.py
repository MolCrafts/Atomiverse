"""Compare public PW(xc="PW92") with live QE on displaced diamond silicon."""

import json
import os
import time

from benchmarks.periodic.adapters import oracle_adapter
from benchmarks.periodic.cases import ROOT
from benchmarks.periodic.pw_python import (
    bulk_silicon,
    compare,
    deck_settings,
    require_close,
    solve,
)


def main():
    threads = int(os.environ["OMP_NUM_THREADS"])
    row, system = bulk_silicon(32, "pw92")
    pin = json.loads((ROOT / "regressions/pw/pw92/qe-si32.jsonl").read_text())
    settings = deck_settings(row, system)
    if (pin["case"], pin["settings"], pin["qe"]) != (
        row.id,
        settings,
        row.model["oracle_version"],
    ):
        raise ValueError("Stale silicon PW92 reference")
    (participant,) = (p for p in row.participants if p.id == row.reference)
    oracle = oracle_adapter(row, system, participant, threads)
    print(
        json.dumps(
            dict(
                case=row.id,
                atoms=len(system.atomic_numbers),
                threads=threads,
                blas_threads=os.environ.get("OPENBLAS_NUM_THREADS"),
                k_points="gamma",
                density_tol=row.model["tol"],
                settings=settings,
                load=os.getloadavg(),
            )
        ),
        flush=True,
    )
    for repeat in range(5):
        start = time.perf_counter()
        reference = oracle()
        qe_time = time.perf_counter() - start
        meta = reference["metadata"]
        for key in ("bands", "fft_grid"):
            require_close(key, meta[key], settings[key])
        print(
            json.dumps(
                dict(
                    repeat=repeat,
                    qe=meta["engine_version"],
                    iterations=meta["iterations"],
                    t_oracle_s=qe_time,
                    observables=reference["observables"],
                )
            ),
            flush=True,
        )

        start = time.perf_counter()
        actual = solve(row, system)
        cpu_time = time.perf_counter() - start
        actual["observables"].update(
            electrons=actual["electrons"], entropy_energy_ry=actual["entropy_ry"]
        )
        compare(row, actual["observables"], pin["observables"])
        errors = compare(row, actual["observables"], reference["observables"])
        print(
            json.dumps(
                dict(
                    repeat=repeat,
                    iterations=actual["iterations"],
                    t_s=cpu_time,
                    errors=errors,
                    load=os.getloadavg(),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
