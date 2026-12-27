"""Qualify the molecular RHF/UHF CPU catalogue against live PySCF."""

import argparse
import tomllib
from collections import Counter
from pathlib import Path

from benchmarks.__main__ import ROOT
from benchmarks.framework.build import verify_receipt
from benchmarks.framework.comparison import complete_samples
from benchmarks.framework.execution import run_campaign, write_json
from benchmarks.framework.provenance import source_info
from benchmarks.framework.reporting import report, roadmap_status
from benchmarks.scf import bench_rhf, bench_uhf

CAPABILITIES = {"hf.rhf.energy", "hf.rhf.gradient", "hf.uhf.energy", "hf.uhf.gradient"}
PARTICIPANTS = {"atv.cpu", "pyscf.cpu"}


def selection():
    specs = (bench_rhf.SPEC, bench_uhf.SPEC)
    # The CLI validates all domains together. This campaign qualifies only HF.
    with (ROOT / "benchmarks/roadmap.toml").open("rb") as stream:
        catalog = tomllib.load(stream)
    if catalog.get("schema") != "atomiverse.benchmark-catalog/1":
        raise ValueError("Unsupported catalogue")
    catalog["capabilities"] = [
        c for c in catalog["capabilities"] if c["id"] in CAPABILITIES
    ]
    capabilities = catalog["capabilities"]
    if Counter(c["id"] for c in capabilities) != Counter(CAPABILITIES):
        raise ValueError("Missing or duplicate HF capability")
    for capability in capabilities:
        if not (ROOT / "docs/roadmap" / capability["chapter"]).is_file():
            raise ValueError(f"Missing roadmap chapter for {capability['id']}")
    policy = {}
    selected = []
    for spec in specs:
        rows = []
        for original in spec.rows:
            if original.capability not in CAPABILITIES:
                continue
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
    expected = Counter((r.capability, r.id) for spec in selected for r in spec.rows)
    for field in ("rows", "cpu_rows"):
        if (
            Counter((c["id"], rid) for c in capabilities for rid in c[field])
            != expected
        ):
            raise ValueError(f"Incomplete or conflicting HF {field}")
    return selected, catalog, policy


def check_build(source, receipt):
    if source["dirty"] is not False or receipt.get("dirty") is not False:
        raise ValueError("Clean checkout and build required")
    settings = receipt["cmake_settings"]
    required = {"ATV_BUILD_HF": "ON", "ATV_BUILD_PYTHON": "ON", "ATV_BUILD_CUDA": "OFF"}
    if not required.items() <= settings.items():
        raise ValueError("Expected an HF CPU Python build")


def check_cells(cells, policy, receipt):
    expected = {
        (rid, system["id"], pid)
        for rid, row in policy.items()
        for system in row["systems"]
        if {"acceptance", "performance"}.intersection(system["tiers"])
        for pid in PARTICIPANTS
    }
    if not expected or Counter(
        (c.row_id, c.system_id, c.participant_id) for c in cells
    ) != Counter(expected):
        raise ValueError("Incomplete or duplicated HF matrix")
    for cell in cells:
        key = (cell.row_id, cell.system_id, cell.participant_id)
        if (
            not cell.required
            or not complete_samples(cell, 5)
            or cell.numerical != "pass"
        ):
            raise ValueError(f"{key}: failed or missing samples: {cell.reason}")
        for obs in cell.observations:
            meta = obs.metadata
            if obs.status != "completed" or meta.get("resource_mismatch") is not False:
                raise ValueError(f"{key}: failed worker or unequal thread resources")
            if cell.participant_id == "atv.cpu":
                if (
                    meta.get("git_commit") != receipt["commit"]
                    or meta.get("git_dirty") is not False
                    or meta.get("binary_sha256") != receipt["binary_sha256"]
                ):
                    raise ValueError(f"{key}: wrong native build")
            elif not meta.get("binary_sha256") or not meta.get("binaries_sha256"):
                raise ValueError(f"{key}: missing PySCF library identity")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-receipt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    selected, catalog, policy = selection()
    source = source_info(ROOT)
    receipt = verify_receipt(args.build_receipt, source)
    check_build(source, receipt)
    bundle = run_campaign(
        selected,
        tier="performance",
        repeats=5,
        warmup=1,
        threads=8,
        timeout=300,
        out=args.out,
        root=ROOT,
        catalog=catalog,
        build_receipt=args.build_receipt,
    )
    bundle.protocol["coverage_policy"] = policy
    if source_info(ROOT) != source or bundle.protocol["build_receipt"] != receipt:
        raise ValueError("Source or receipt changed during campaign")
    check_cells(bundle.cells, policy, receipt)
    qualified = {
        r["capability_id"]
        for r in roadmap_status(bundle)
        if r["backend"] == "cpu"
        and r["coverage_complete"]
        and r["numerical_pass"]
        and r["official_source"]
    }
    if qualified != CAPABILITIES:
        raise ValueError(f"Incomplete qualification: {CAPABILITIES - qualified}")
    report(bundle, args.out, snapshot=False)
    write_json(args.out / "results.json", bundle.model_dump())
    print(bundle.summary)


if __name__ == "__main__":
    main()
