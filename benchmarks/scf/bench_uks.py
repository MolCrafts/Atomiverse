"""Open-shell KS, including a fully polarized one-electron channel."""

from benchmarks.framework.specification import Method, System
from benchmarks.scf.dft import row, systems

SPEC = Method(
    id="uks",
    rows=[
        row(
            "UKS",
            "WB97M",
            "energy",
            ["wb97m_water_cation", "peroxide_cation"],
            basis="def2-TZVPPD",
            vv10=True,
        ),
        row("UKS", "LSDA", "hessian", ["o2_triplet", "ethyl"]),
    ]
    + [
        row("UKS", xc, task, ["h2_plus", "o2_triplet"])
        for xc in [
            "LSDA",
            "PBE",
            "PBEsol",
            "RevPBE",
            "RPBE",
            "OptB88VdW",
            "PW86PBE",
            "PW92",
            "PBE0",
            "CAMB3LYP",
        ]
        for task in ["energy", "forces"]
    ]
    + [
        row("UKS", xc, task, ["h2_plus", "o2_triplet"], basis="def2-SVP")
        for xc in ["PBE", "PBEsol", "RevPBE", "RPBE", "PBE0", "CAMB3LYP"]
        for task in ["energy", "forces"]
    ]
    + [
        row(
            "UKS",
            "WB97M",
            task,
            ["wb97m_water_cation", "peroxide_cation"],
            basis="def2-TZVPPD",
        )
        for task in ["energy", "forces"]
    ],
)

_chain = systems("water_chain16")[0]
_doublet = System(
    id="water7_oh",
    label="Seven parallel waters and a terminal OH radical",
    spin=1,
    tiers=["acceptance", "performance"],
    atomic_numbers=_chain.atomic_numbers[:23],
    positions_angstrom=_chain.positions_angstrom[:23],
)

for _row in SPEC.rows:
    if _row.model["xc"] == "PBEsol" and _row.model["basis"] == "def2-SVP":
        _row.systems.append(_doublet)

if __name__ == "__main__":
    from benchmarks.__main__ import method_main

    raise SystemExit(method_main(SPEC))
