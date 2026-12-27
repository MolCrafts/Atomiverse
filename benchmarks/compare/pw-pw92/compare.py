"""Compare public PW(xc="PW92") with live QE on displaced diamond silicon."""

import json
import os
import time

from benchmarks.periodic.adapters import oracle_adapter
from benchmarks.periodic.bench_pw import SPEC
from benchmarks.periodic.cases import ROOT, _fixture
from benchmarks.periodic.pw_python import compare, deck_settings, require_close, solve


def main():
    threads = int(os.environ["OMP_NUM_THREADS"])
    (base,) = (row for row in SPEC.rows if row.id == "pw.al2-rks-local.pw92")
    deck = ROOT / "regressions/pw/pw92/qe-inputs/si32-rks-pw92/input.in"
    system, geometry = _fixture("pw", "si32-rks", deck, 0)
    atoms = len(system.atomic_numbers)
    model = dict(
        base.model,
        **geometry,
        expected_electrons=4 * atoms,
        extra_bands=atoms,
        max_iter=250,
    )
    row = base.model_copy(
        update=dict(
            id="pw.si32-rks.pw92", label=system.label, systems=[system], model=model
        )
    )
    settings = deck_settings(row, system)
    (participant,) = (p for p in row.participants if p.id == row.reference)
    oracle = oracle_adapter(row, system, participant, threads)
    print(
        json.dumps(
            dict(
                case=row.id,
                atoms=atoms,
                threads=threads,
                blas_threads=os.environ.get("OPENBLAS_NUM_THREADS"),
                k_points="gamma",
                density_tol=model["tol"],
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
