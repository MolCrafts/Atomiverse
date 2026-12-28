"""Two lowest Ms=0 roots with a common set of optimized orbitals."""
from benchmarks.framework.specification import Check, Method, Row
from benchmarks.scf.bench_casscf import SPEC as CASSCF
from benchmarks.scf.hf import systems

_base = CASSCF.rows[0]
_water, _chain = systems("water", "water_chain16")
for system in (_water, _chain):
    system.id += "_asymmetric"
    system.label += ", first hydrogen displaced by 0.18 Angstrom along y"
    system.positions_angstrom[1][1] += 0.18

SPEC = Method(id="sa-casscf", rows=[Row(
    id="sa-casscf.sto3g.energy",
    label="State-averaged CASSCF(2,2)/STO-3G",
    capability="post-hf.sa-casscf.energy",
    task="energy",
    model={**_base.model, "weights": [0.75, 0.25], "max_macro": 500},
    systems=[_base.systems[0], _water, _chain],
    participants=_base.participants,
    reference=_base.reference,
    checks=[*_base.checks, Check(observable="root_energies_hartree", unit="Ha", atol=1e-8,
                                justification="Individual direct_spin1 roots in energy order at common orbitals.")],
)])

if __name__ == "__main__":
    from benchmarks.__main__ import method_main
    raise SystemExit(method_main(SPEC))
