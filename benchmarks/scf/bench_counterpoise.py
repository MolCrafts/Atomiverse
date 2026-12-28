"""Five Cartesian RHF energies for two equal halves of an even number of waters in OHH order."""

from benchmarks.framework.specification import Check, Method, System
from benchmarks.scf import hf

# Twelve waters are the largest even chain whose packed ERIs fit 4000 MB
# (228**4 bytes, versus 266**4 bytes for fourteen waters).
_chain = hf.systems("water_chain16")[0]
_row = hf.row("RHF", "631gs.counterpoise", "counterpoise", "6-31G*", [])
_row.systems = [
    hf.eight_water_chain(),
    System(
        id="water_chain12",
        label="Twelve waters, six per fragment (228 Cartesian AOs)",
        atomic_numbers=_chain.atomic_numbers[:36],
        positions_angstrom=_chain.positions_angstrom[:36],
        tiers=["performance"],
    ),
]
_row.capability = "multiscale.counterpoise"
_row.cuda_only = False
_row.participants = [p for p in _row.participants if p.backend == "cpu"]
_row.model.update(conv_tol_dm=0, max_memory_mb=4000, level_shift=0)
_row.checks = [
    Check(
        observable=name,
        unit="Ha",
        atol=1e-8,
        justification="Cartesian PySCF five-leg pin in regressions/scf/rhf/REFERENCE.md.",
    )
    for name in ("e_dimer", "e_a", "e_b", "e_a_ghost", "e_b_ghost", "e_int_raw", "e_int_cp", "bsse")
]
SPEC = Method(id="counterpoise", rows=[_row])
