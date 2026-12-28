"""Closed-shell KS energies and complete analytic molecular forces."""

from benchmarks.framework.specification import Method
from benchmarks.scf.dft import row

SPEC = Method(
    id="rks",
    rows=[
        row(
            "RKS",
            "WB97M",
            "energy",
            ["wb97m_water", "peroxide"],
            basis="def2-TZVPPD",
            vv10=True,
        ),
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
                ["water"]
                + (["water_asymmetric"] if task == "forces" else [])
                + (["water_chain12", "water_chain16"] if xc == "PBEsol" else [])
                + (["water_chain16"] if (xc, task) == ("PBE0", "energy") else []),
                basis="def2-SVP",
            )
            for xc in ["PBE", "PBEsol", "RevPBE", "RPBE", "PBE0", "CAMB3LYP"]
            for task in ["energy", "forces"]
        ],
    ],
)

if __name__ == "__main__":
    from benchmarks.__main__ import method_main

    raise SystemExit(method_main(SPEC))
