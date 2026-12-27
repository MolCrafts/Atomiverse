"""Restricted open-shell LSDA on triplet oxygen."""

from benchmarks.framework.specification import Method
from benchmarks.scf.dft import row
from benchmarks.scf.hf import hydrated_oxygen

SPEC = Method(
    id="roks",
    rows=[row("ROKS", "LSDA", task, ["o2_triplet"]) for task in ["energy", "forces"]],
)

for _row in SPEC.rows:
    _row.systems.append(hydrated_oxygen())

if __name__ == "__main__":
    from benchmarks.__main__ import method_main

    raise SystemExit(method_main(SPEC))
