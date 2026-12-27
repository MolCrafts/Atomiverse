"""Spin-conserving LSDA response on triplet oxygen and a hydrated cluster."""

from benchmarks.framework.specification import Check, Method, Row, System
from benchmarks.scf.dft import row, systems

_ks = row("UKS", "LSDA", "energy", ["o2_triplet"])
_oxygen = _ks.systems[0]
_oxygen.tiers = ["smoke", "acceptance"]
_chain = systems("water_chain16")[0]
_cluster = System(
    id="o2_water3",
    label="Triplet oxygen and three waters",
    tiers=["performance"],
    atomic_numbers=_oxygen.atomic_numbers + _chain.atomic_numbers[:9],
    positions_angstrom=_oxygen.positions_angstrom
    + [[x + 4.0, y, z] for x, y, z in _chain.positions_angstrom[:9]],
    spin=_oxygen.spin,
)

SPEC = Method(id="uks-tddft", rows=[])
for molecule, roots in ((_oxygen, 5), (_cluster, 366)):
    SPEC.rows.append(
        Row(
            id=f"uks-tddft.{molecule.id}",
            label=f"UKS LSDA/STO-3G full response, {roots} roots",
            capability="excited-states.uks-tddft",
            task="tddft",
            model={**_ks.model, "n_states": roots, "td_conv_tol": 1e-9},
            systems=[molecule],
            participants=[p for p in _ks.participants if p.backend == "cpu"],
            reference=_ks.reference,
            checks=[
                *_ks.checks,
                Check(
                    observable="excitation_ev",
                    unit="eV",
                    atol=1e-4,
                    justification="Ordered full-response roots per regressions/scf/tddft/REFERENCE.md.",
                ),
            ],
        )
    )

if __name__ == "__main__":
    import sys
    import tempfile

    from benchmarks.__main__ import method_main

    if len(sys.argv) == 1:
        sys.argv.extend(["--no-snapshot", "--out", tempfile.mkdtemp(prefix="uks-tddft-")])
    raise SystemExit(method_main(SPEC))
