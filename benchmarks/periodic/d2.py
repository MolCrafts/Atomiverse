"""Run one archived D2 deck through the common periodic participant."""

import argparse
import json
import os
from pathlib import Path

from benchmarks.framework.provenance import file_hash
from benchmarks.periodic.adapters import atv_adapter
from benchmarks.periodic.bench_pw import SPEC
from benchmarks.periodic.cases import ROOT, _fixture


def d2_row(deck: Path):
    fixture = "sic-d2" if deck.stem.startswith("sic-") else "d2-dispersion"
    row = next(item for item in SPEC.rows if item.id == f"pw.{fixture}.pbe")
    system, geometry = _fixture("pw", fixture, deck, 0)
    model = {**row.model, **geometry}
    if "london_d2" not in geometry:
        model.pop("london_d2")
    return row.model_copy(update={"model": model, "systems": [system]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    digest = file_hash(args.input)
    cases = ROOT / "regressions/pw/d2-dispersion"
    deck = next((path for path in cases.glob("*.in") if file_hash(path) == digest), None)
    if deck is None:
        parser.error("expected a byte-identical archived water or SiC D2 deck")
    row = d2_row(deck)
    for asset, expected in row.model["oracle_assets"].items():
        staged = args.input.with_name(Path(asset).name)
        if staged.exists() and file_hash(staged) != expected:
            parser.error(f"potential differs from the archived asset: {staged}")
    participant = next(item for item in row.participants if item.id == f"atv.{args.backend}")
    threads = int(os.environ.setdefault("OMP_NUM_THREADS", "8"))
    result = atv_adapter(row, row.systems[0], participant, threads)()
    print(json.dumps({"case": deck.stem, "backend": args.backend, **result}, allow_nan=False))
