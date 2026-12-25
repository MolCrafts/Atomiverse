"""Ground-state UCCSD on a triplet and two closed-shell controls."""

from benchmarks.framework.specification import Check, Method, Row
from benchmarks.scf.hf import row

_uhf = row(
    "UHF",
    "sto3g.energy",
    "energy",
    "STO-3G",
    ["o2_triplet", "water", "h2"],
    guess="minao",
)
_cpu, _cuda, _oracle, _ = _uhf.participants
_cuda.available = False
_cuda.unavailable_reason = "Native CUDA UCCSD is not implemented"
SPEC = Method(
    id="uccsd",
    rows=[
        Row(
            id="uccsd.sto3g.energy",
            label="All-electron UCCSD/STO-3G energy",
            capability="post-hf.uccsd.energy",
            task="energy",
            model={**_uhf.model, "correlation": "UCCSD", "frozen": 0, "max_cycle": 100},
            systems=_uhf.systems,
            participants=[_cpu, _cuda, _oracle],
            reference=_oracle.id,
            checks=[
                Check(
                    observable=name,
                    unit="Ha",
                    atol=1e-8 if name == "hf_energy_hartree" else 1e-6,
                    justification="PySCF UHF and UCCSD at the archived coupled-cluster energy tolerances.",
                )
                for name in (
                    "energy_hartree",
                    "hf_energy_hartree",
                    "correlation_energy_hartree",
                )
            ]
            + [
                Check(
                    observable=name,
                    unit="dimensionless",
                    atol=1e-10,
                    justification="Independent unmixed update at the returned amplitudes.",
                )
                for name in ("residual_l2", "residual_max")
            ],
        )
    ],
)

if __name__ == "__main__":
    from benchmarks.__main__ import method_main

    raise SystemExit(method_main(SPEC))
