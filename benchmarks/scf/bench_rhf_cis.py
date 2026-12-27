"""Closed-shell singlet and triplet spectra from one fresh RHF per participant."""

from benchmarks.framework.specification import Check, Method, Row, System
from benchmarks.scf.hf import eight_water_chain, row, systems

_h = 0.629118
_methane = System(
    id="ch4",
    label="Methane",
    atomic_numbers=[6, 1, 1, 1, 1],
    positions_angstrom=[
        [0, 0, 0],
        [_h, _h, _h],
        [-_h, -_h, _h],
        [_h, -_h, -_h],
        [-_h, _h, -_h],
    ],
)
_formaldehyde = System(
    id="ch2o-tda",
    label="Formaldehyde",
    tiers=["acceptance", "performance"],
    atomic_numbers=[6, 8, 1, 1],
    positions_angstrom=[
        [0, 0, 0],
        [0, 0, 1.203],
        [0.9345370953, 0, -0.5783091021],
        [-0.9345370953, 0, -0.5783091021],
    ],
)
_chain16 = systems("water_chain16")[0].model_copy(update={"tiers": ["acceptance", "performance"]})
SPEC = Method(id="rhf-cis", rows=[])
for suffix, basis, molecule, roots in (
    ("methane", "STO-3G", _methane, 20),
    ("formaldehyde", "6-31G*", _formaldehyde, 208),
    ("water", "STO-3G", eight_water_chain(), 640),
    ("water8-low", "STO-3G", eight_water_chain(), 8),
    ("water16-low", "STO-3G", _chain16, 8),
):
    rhf = row("RHF", suffix, "cis", basis, [], guess="minao", energy_atol=1e-6)
    SPEC.rows.append(
        Row(
            id=f"rhf-cis.{suffix}",
            label=f"RHF CIS {basis} {suffix}",
            capability="excited-states.rhf.cis",
            task="cis",
            model={
                **rhf.model,
                "n_states": roots,
                "td_conv_tol": 1e-9,
                "td_max_cycle": 300,
            },
            systems=[molecule],
            participants=[p for p in rhf.participants if p.backend == "cpu"],
            reference=rhf.reference,
            checks=[
                *rhf.checks,
                *[
                    Check(
                        observable=f"{channel}_{name}",
                        unit=unit,
                        atol=tol,
                        justification="CIS archive limits, with invariant sums over multiplets within 1e-6 eV.",
                    )
                    for channel in ("singlet", "triplet")
                    for name, unit, tol in (
                        ("energy_ev", "eV", 1e-4),
                        ("strength", "1", 1e-3),
                        ("gram", "au^2", 1e-5),
                    )
                ],
            ],
        )
    )

if __name__ == "__main__":
    from benchmarks.__main__ import method_main

    raise SystemExit(method_main(SPEC))
