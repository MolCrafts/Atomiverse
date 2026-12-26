"""UHF energy before updating the initial MINAO density."""

from benchmarks.framework.specification import Check, Method, Row, System
from benchmarks.scf.hf import participants

atoms = [
    System(
        id=symbol.lower(),
        label=symbol,
        atomic_numbers=[z],
        positions_angstrom=[[0, 0, 0]],
        spin=spin,
        tiers=["acceptance"],
    )
    for symbol, z, spin in [
        ("F", 9, 1),
        ("Na", 11, 1),
        ("Mg", 12, 0),
        ("Al", 13, 1),
        ("Si", 14, 2),
        ("P", 15, 3),
        ("S", 16, 2),
        ("Cl", 17, 1),
    ]
]
salt = System(
    id="nacl",
    label="NaCl",
    atomic_numbers=[11, 17],
    positions_angstrom=[[0, 0, 0], [0.31, -0.42, 2.31]],
    tiers=["smoke", "acceptance"],
)
cluster = System(
    id="nacl12",
    label="Distorted (NaCl)12",
    atomic_numbers=[11, 17] * 12,
    positions_angstrom=[
        [
            3.9 * (i % 3) + 0.31 * j,
            3.9 * ((i // 3) % 2) - 0.42 * j,
            5.2 * (i // 6) + 2.31 * j + 0.013 * i,
        ]
        for i in range(12)
        for j in range(2)
    ],
    tiers=["performance"],
)
neon = System(
    id="ne",
    label="Ne",
    atomic_numbers=[10],
    positions_angstrom=[[0, 0, 0]],
    tiers=["acceptance"],
)

SPEC = Method(
    id="guess",
    rows=[
        Row(
            id=f"guess.{suffix}.minao",
            capability="hf.guess",
            label=f"UHF {basis} MINAO initial energy",
            task="initial_energy",
            model=dict(
                method="UHF",
                comparison_class="matched_accuracy",
                basis=basis,
                cartesian=True,
                init_guess="minao",
                conv_tol=1e-12,
                conv_tol_grad=1e-8,
                max_cycle=1,
                damping=0.0,
                diis_space=8,
                diis_start_cycle=1,
                neel=False,
                spin_rotation=0.0,
            ),
            systems=systems,
            reference="pyscf.cpu",
            participants=[
                p
                for p in participants("UHF", basis, "initial_energy", "minao")
                if p.backend == "cpu"
            ],
            checks=[
                Check(
                    observable="energy_hartree",
                    unit="Ha",
                    atol=1e-9,
                    justification="PySCF balanced MINAO energy before any density update.",
                )
            ],
        )
        for suffix, basis, systems in [
            ("631g", "6-31G", [*atoms, salt, cluster]),
            ("def2tzvppd", "def2-TZVPPD", [neon]),
        ]
    ],
)

if __name__ == "__main__":
    from benchmarks.__main__ import method_main

    raise SystemExit(method_main(SPEC))
