"""All-electron restricted CCSD with Jacobi and DIIS amplitude updates."""
from benchmarks.framework.specification import Check, Method, Row
from benchmarks.scf.hf import row

_rhf = row("RHF", "sto3g.energy", "energy", "STO-3G", ["he", "h2", "water", "water_chain16"])
_cpu, _cuda, _oracle, _ = _rhf.participants
SPEC = Method(id="rccsd", rows=[
    Row(
        id=f"rccsd.sto3g.{mode}.energy",
        label=f"Restricted CCSD/STO-3G energy ({mode.upper()})",
        capability="post-hf.rccsd.energy",
        task="energy",
        model={**_rhf.model, "correlation": "CCSD",
               "ccsd": {"diis": mode == "diis", "tol": 1e-10, "max_iter": 100}},
        systems=_rhf.systems,
        participants=[_cpu, _cuda, _oracle],
        reference=_rhf.reference,
        checks=[
            Check(observable=name, unit="Ha", atol=1e-6,
                  justification="Archived restricted CCSD energy tolerance against converged PySCF.")
            for name in ("energy_hartree", "hf_energy_hartree", "correlation_energy_hartree")
        ],
    ) for mode in ("jacobi", "diis")
])

if __name__ == "__main__":
    from benchmarks.__main__ import method_main
    raise SystemExit(method_main(SPEC))
