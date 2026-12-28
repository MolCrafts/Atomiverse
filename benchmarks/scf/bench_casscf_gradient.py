"""Standalone Cartesian CASSCF forces against PySCF.

Atomiverse records the input model in requested_settings. In resolved_settings,
rhf_iterations and rhf_converged describe the reference solve. The forces API
returns only forces, so macroiterations is reported as "not_exposed".
"""

from benchmarks.framework.specification import Method, Row
from benchmarks.scf.hf import row

_base = row("RHF", "sto3g.forces", "forces", "STO-3G", ["h2", "water"])
SPEC = Method(
    id="casscf_gradient",
    rows=[
        Row(
            id="casscf.sto3g.gradient",
            label="CASSCF(2,2)/STO-3G analytic forces",
            capability="post-hf.casscf.gradient",
            task="forces",
            model=dict(_base.model, correlation="CASSCF", ncas=2, nelecas=2,
                       conv_tol_grad=1e-9, orb_tol=1e-9, max_macro=150),
            systems=_base.systems,
            participants=[p for p in _base.participants if p.id in {"atv.cpu", "pyscf.cpu"}],
            reference="pyscf.cpu",
            checks=_base.checks,
        )
    ],
)

if __name__ == "__main__":
    from benchmarks.__main__ import method_main

    raise SystemExit(method_main(SPEC))
