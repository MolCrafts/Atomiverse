"""Qualify the molecular RHF/UHF CPU catalogue against live PySCF."""


import tomllib

from benchmarks.__main__ import ROOT
from benchmarks.scf import bench_rhf, bench_uhf

CAPABILITIES = {"hf.rhf.energy", "hf.rhf.gradient", "hf.uhf.energy", "hf.uhf.gradient"}
PARTICIPANTS = {"atv.cpu", "pyscf.cpu"}


def selection():
    specs = (bench_rhf.SPEC, bench_uhf.SPEC)
    catalog = tomllib.loads((ROOT / "benchmarks/roadmap.toml").read_text())
    if catalog["schema"] != "atomiverse.benchmark-catalog/1":
        raise ValueError("Unsupported catalogue")
    catalog["capabilities"] = [
        c for c in catalog["capabilities"] if c["id"] in CAPABILITIES
    ]
    ids = {rid: c["id"] for c in catalog["capabilities"] for rid in c["cpu_rows"]}
    policy = {}
    selected = []
    for spec in specs:
        rows = []
        for original in spec.rows:
            if original.capability not in CAPABILITIES:
                continue
            if original.capability != ids.get(original.id):
                raise ValueError(f"Wrong CPU capability for {original.id}")
            policy[original.id] = {
                "systems": [
                    s.model_dump(include={"id", "tiers"}) for s in original.systems
                ]
            }
            row = original.model_copy(deep=True)
            row.participants = [p for p in row.participants if p.id in PARTICIPANTS]
            if {
                p.id for p in row.participants if p.required and p.available
            } != PARTICIPANTS:
                raise ValueError(f"Missing CPU participant for {row.id}")
            for system in row.systems:
                if "acceptance" in system.tiers and "performance" not in system.tiers:
                    system.tiers.append("performance")
            # Match the effective Cartesian g-shell force criterion in MeanFieldMethod.
            if (
                row.task == "forces"
                and row.model["cartesian"]
                and row.model["basis"] == "def2-TZVPPD"
            ):
                row.model["conv_tol_grad"] = min(row.model["conv_tol_grad"], 1e-11)
            rows.append(row)
        if rows:
            selected.append(spec.model_copy(update={"rows": rows}))
    if (
        set(policy) != ids.keys()
        or {c["id"] for c in catalog["capabilities"]} != CAPABILITIES
    ):
        raise ValueError("Incomplete HF catalogue")
    return selected, catalog, policy
