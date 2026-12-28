"""Canonical restricted triples on parallel waters with one frozen core per oxygen."""

from benchmarks.framework.specification import Check, Method, Row
from benchmarks.scf.hf import eight_water_chain, row

_rhf = row("RHF", "sto3g.energy", "energy", "STO-3G", ["water", "water_chain16"])
SPEC = Method(id="triples", rows=[
    Row(
        id=f"triples.sto3g.water{n}.energy",
        label=f"Restricted CCSD(T)/STO-3G on {n} waters",
        capability="post-hf.triples.energy",
        task="energy",
        model={**_rhf.model, "correlation": "CCSD", "triples": True,
               "ccsd": {"diis": True, "tol": 1e-10, "max_iter": 100, "frozen": n}},
        systems=[system],
        participants=[p for p in _rhf.participants if p.backend == "cpu"],
        reference=_rhf.reference,
        checks=[Check(observable=key, unit="Ha", atol=1e-7,
                      justification="Absolute restricted triples and total gates in coupled-cluster/REFERENCE.md.")
                for key in ("energy_hartree", "triples_hartree")],
    ) for n, system in [(1, _rhf.systems[0]), (8, eight_water_chain()), (16, _rhf.systems[1])]
])

if __name__ == "__main__":
    from benchmarks.__main__ import method_main
    raise SystemExit(method_main(SPEC))
