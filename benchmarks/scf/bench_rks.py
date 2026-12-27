"""Closed-shell KS energies and complete analytic molecular forces."""

from benchmarks.framework.specification import Method, System
from benchmarks.scf.dft import row, systems

SPEC = Method(
    id="rks",
    rows=[
        row("RKS", "PW92", "energy", ["water", "water_asymmetric"]),
        row("RKS", "PW92", "forces", ["water", "water_asymmetric"]),
        row("RKS", "PW92", "energy", ["water", "water_chain16"], basis="def2-SVP"),
        row("RKS", "LSDA", "hessian", ["water", "ethane"]),
        *[
            row("RKS", "WB97M", task, ["wb97m_water", "peroxide"], basis="def2-TZVPPD")
            for task in ["energy", "forces"]
        ],
        *[
            row("RKS", xc, "energy", ["water"])
            for xc in [
                "LSDA",
                "PBE",
                "PBEsol",
                "RevPBE",
                "RPBE",
                "OptB88VdW",
                "PW86PBE",
                "BLYP",
                "B3LYP",
                "PBE0",
                "CAMB3LYP",
            ]
        ],
        *[
            row("RKS", xc, "forces", ["h2_stretched", "water"])
            for xc in ["PBE", "PBE0", "CAMB3LYP"]
        ],
        *[
            row("RKS", xc, "forces", ["water_asymmetric"])
            for xc in ["PBEsol", "RevPBE", "RPBE", "OptB88VdW", "PW86PBE"]
        ],
        *[
            row(
                "RKS",
                xc,
                task,
                ["water", "water_asymmetric"]
                if task == "forces"
                else (["water", "water_chain16"] if xc == "PBE0" else ["water"]),
                basis="def2-SVP",
            )
            for xc in ["PBE", "PBEsol", "RevPBE", "RPBE", "PBE0", "CAMB3LYP"]
            for task in ["energy", "forces"]
        ],
    ],
)

_chain = systems("water_chain16")[0]
_pbesol = next(r for r in SPEC.rows if r.id == "rks.pbesol.def2svp.energy")
_pbesol.systems.extend(
    [
        System(
            id="water_chain12",
            label="12 parallel waters at 4 Angstrom intervals",
            tiers=["performance"],
            atomic_numbers=_chain.atomic_numbers[:36],
            positions_angstrom=_chain.positions_angstrom[:36],
        ),
        _chain,
    ]
)

if __name__ == "__main__":
    from benchmarks.__main__ import method_main

    raise SystemExit(method_main(SPEC))
