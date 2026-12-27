"""Pin QE 7.6 BLYP, identical PBE controls and the Si32 throughput deck."""

import argparse
import json
import os
from pathlib import Path

from benchmarks.periodic.adapters import oracle_adapter
from benchmarks.periodic.pw_python import ROOT, bulk_silicon, catalogue, deck_settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("cases", nargs="+")
    args = parser.parse_args()
    os.environ["ATV_BENCH_PW_X"] = str(args.pw.resolve())
    cases = list(catalogue(blyp=True))
    if args.cases != [row.id for row, _ in cases]:
        parser.error("Expected the BLYP and PBE pairs in catalogue order")
    for (row, _), (control, _) in zip(cases[::2], cases[1::2], strict=True):
        deck = (ROOT / row.model["oracle_input"]).read_text()
        pbe = (ROOT / control.model["oracle_input"]).read_text()
        if (
            deck != pbe.replace("input_dft='pbe'", "input_dft='blyp'")
            or row.model["oracle_assets"] != control.model["oracle_assets"]
        ):
            raise ValueError(f"{row.id}: mismatched PBE control")
    records = []
    for row, system in [*cases, bulk_silicon(32, "blyp")]:
        settings = deck_settings(row, system)
        (qe,) = (p for p in row.participants if p.id == "qe.cpu")
        result = oracle_adapter(
            row, system, qe, int(os.environ["OMP_NUM_THREADS"]), population=True
        )()
        meta = result["metadata"]
        del meta["binary_path"], meta["requested_threads"]
        if (
            "(" not in meta["xc"]
            or meta["bands"] != settings["bands"]
            or meta["fft_grid"] != settings["fft_grid"]
            or result["observables"]["electrons"] != row.model["expected_electrons"]
        ):
            raise ValueError(f"{row.id}: unexpected QE settings {meta}")
        line = json.dumps(
            dict(case=row.id, settings=settings, **result), allow_nan=False
        )
        print(line, flush=True)
        records.append(line)
    args.output.write_text("\n".join(records) + "\n")


if __name__ == "__main__":
    main()
