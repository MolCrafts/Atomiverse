"""Lowest singlet and triplet RKS Tamm-Dancoff excitations against PySCF."""

from benchmarks.framework.specification import Check, Method, Row
from benchmarks.scf.dft import row
from benchmarks.scf.hf import HARTREE_IN_EV, eight_water_chain

SPEC = Method(
    id="rks-tda",
    rows=[
        Row(
            id=case,
            label=f"RKS {xc}/STO-3G TDA on eight waters",
            capability="excited-states.rks-tda",
            task="tda",
            model={
                **rks.model,
                "conv_tol": 1e-10,
                "conv_tol_grad": 1e-5,
                "max_cycle": 100,
                "n_states": 8,
                "td_conv_tol": 1e-9,
                "td_max_cycle": 300,
                "td_lindep": 1e-24,
            },
            systems=[eight_water_chain()],
            participants=[p for p in rks.participants if p.backend == "cpu"],
            reference=rks.reference,
            checks=[
                rks.checks[0],
                *[
                    Check(
                        observable=f"{channel}_energy_ev",
                        unit="eV",
                        atol=1e-4 if xc == "LSDA" else HARTREE_IN_EV * 1e-6,
                        justification="Matched-grid RKS TDA archive limit per root.",
                    )
                    for channel in ("singlet", "triplet")
                ],
            ],
        )
        for case, xc in (("rks-tda.water", "LSDA"), ("rks-tda.cam-water", "CAMB3LYP"))
        for rks in [row("RKS", xc, "energy", [])]
    ],
)

if __name__ == "__main__":
    from benchmarks.__main__ import method_main

    raise SystemExit(method_main(SPEC))
