"""All-electron restricted CC2 with DIIS and Jacobi amplitude updates."""

from benchmarks.framework.specification import Check, Method, Row
from benchmarks.scf.hf import eight_water_chain, row, systems

_rhf = row("RHF", "sto3g.energy", "energy", "STO-3G", ["h2", "water"])
_cpu, _cuda, _oracle, _ = _rhf.participants
_cuda.available = False
_cuda.unavailable_reason = "CUDA CC2 is not implemented"

SPEC = Method(
    id="cc2",
    rows=[
        Row(
            id=f"cc2.sto3g.{mode}.energy",
            label=f"Restricted CC2/STO-3G energy ({mode})",
            capability="post-hf.cc2.energy",
            task="energy",
            model={**_rhf.model, "correlation": "CC2",
                   "cc2": {"diis": mode == "diis", "tol": 1e-12, "max_iter": 100}},
            systems=[*_rhf.systems, eight_water_chain(), *systems("water_chain16")],
            participants=[_cpu, _cuda, _oracle],
            reference=_oracle.id,
            checks=[
                Check(observable=name, unit="Ha", atol=1e-6,
                      justification="Closed-shell PySCF RCCSD(cc2=True) at the archived CC2 tolerance.")
                for name in ("energy_hartree", "hf_energy_hartree", "correlation_energy_hartree")
            ],
        )
        for mode in ("diis", "jacobi")
    ],
)

if __name__ == "__main__":
    from benchmarks.__main__ import method_main
    raise SystemExit(method_main(SPEC))
