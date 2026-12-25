"""Isolated PBE-D3(BJ) through the molecular Evaluate client and simple-dftd3."""

from benchmarks.framework.specification import Method, Row
from benchmarks.scf.bench_d3_zero import SPEC as D3_ZERO

reference = D3_ZERO.rows[0]
SPEC = Method(
    id="d3bj",
    rows=[
        Row(
            id="d3bj.pbe.forces",
            capability="dft.d3bj.forces",
            label="PBE-D3(BJ) molecular correction",
            task="forces",
            model={**reference.model, "damping": "bj"},
            systems=reference.systems,
            participants=[p for p in reference.participants if p.backend == "cpu"],
            reference=reference.reference,
            checks=[
                check.model_copy(update={"atol": 1e-7})
                if check.observable == "forces_hartree_per_bohr"
                else check
                for check in reference.checks
            ],
        )
    ],
)

if __name__ == "__main__":
    from benchmarks.__main__ import method_main

    raise SystemExit(method_main(SPEC))
