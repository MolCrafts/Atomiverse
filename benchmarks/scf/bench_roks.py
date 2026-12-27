"""Restricted open-shell LSDA on triplet oxygen."""

from benchmarks.framework.specification import Method, System
from benchmarks.scf.dft import row, systems

_oxygen, _chain = systems("o2_triplet", "water_chain16")
_cluster = System(
    id="o2_water16",
    label="Triplet oxygen beside a 16-water chain",
    spin=_oxygen.spin,
    tiers=["performance"],
    atomic_numbers=_oxygen.atomic_numbers + _chain.atomic_numbers,
    positions_angstrom=[[x - 4.0, y, z] for x, y, z in _oxygen.positions_angstrom]
    + _chain.positions_angstrom,
)

SPEC = Method(
    id="roks",
    rows=[row("ROKS", "LSDA", task, ["o2_triplet"]) for task in ["energy", "forces"]],
)

for _row in SPEC.rows:
    _row.systems.append(_cluster)

if __name__ == "__main__":
    from benchmarks.__main__ import method_main

    raise SystemExit(method_main(SPEC))
