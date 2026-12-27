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
    import argparse
    import tempfile
    import tomllib
    from pathlib import Path

    from benchmarks.framework.execution import run_campaign
    from benchmarks.framework.reporting import report

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=("smoke", "acceptance", "performance"), default="smoke")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or Path(tempfile.mkdtemp(prefix="uks-tddft-"))
    root = Path(__file__).resolve().parents[2]
    catalog = tomllib.loads((root / "benchmarks/roadmap.toml").read_text())
    capability, = (c for c in catalog["capabilities"] if c["id"] == SPEC.rows[0].capability)
    bundle = run_campaign(
        [SPEC],
        tier=args.tier,
        repeats=5 if args.tier == "performance" else 1,
        warmup=1,
        threads=1,
        timeout=300,
        out=out,
        root=root,
        catalog={**catalog, "capabilities": [capability]},
    )
    report(bundle, out, snapshot=False)
    print(bundle.summary)
    print(out / "matrix.html")
    raise SystemExit(0 if bundle.summary["complete"] else 1)
