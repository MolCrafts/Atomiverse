"""Pin unstrained H3 UKS levels alongside the original numerical-stress runs."""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.framework.comparison import compare_values
from benchmarks.framework.provenance import file_hash
from benchmarks.periodic.adapters import oracle_adapter
from benchmarks.periodic.bench_gpw import SPEC


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cp2k", required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ["ATV_BENCH_CP2K"] = args.cp2k
    threads = int(os.environ["OMP_NUM_THREADS"])
    pins = {}
    for row in SPEC.rows:
        if not row.id.startswith("gpw.h3-uks."):
            continue
        participant = next(p for p in row.participants if p.engine == "cp2k")
        deck = args.inputs.resolve() / (row.id.replace(".", "-") + ".inp")
        companion = row.model_copy(deep=True)
        companion.model.update(
            oracle_input=str(deck),
            oracle_input_sha256=file_hash(deck),
            stress_kind=None,
        )
        result = oracle_adapter(companion, row.systems[0], participant, threads)()
        original = oracle_adapter(row, row.systems[0], participant, threads)()
        meta = result["metadata"]
        values = result["observables"]
        for key, tol in (("energy_hartree", 1e-10), ("forces_hartree_per_bohr", 1e-8)):
            if not compare_values(values[key], original["observables"][key], tol, 0)[
                "pass"
            ]:
                raise ValueError(f"{row.id}: companion changed {key}")
        for name, level in zip(
            ("alpha 2", "beta 1", "beta 2"), values["levels_hartree"], strict=True
        ):
            print(
                f"CP2K {meta['engine_version']} {row.id} {name} {level:.15f} Ha",
                flush=True,
            )
        pins[row.id] = {
            "input": deck.name,
            "original_input_sha256": row.model["oracle_input_sha256"],
            **{key: value for key, value in meta.items() if key != "binary_path"},
            **original["observables"],
            "levels_hartree": values["levels_hartree"],
            "mo_lines": values["mo_lines"],
        }
    if len(pins) != 4:
        raise ValueError("Expected four Gamma UKS cases")
    args.output.write_text(json.dumps(pins, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
