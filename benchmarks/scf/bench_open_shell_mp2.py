"""All-electron UMP2 and diagonal-denominator ROHF MP2."""

from benchmarks.framework.specification import Check, Method, Row
from benchmarks.scf.hf import hydrated_oxygen, row

_rows = []
for reference, method in (("UHF", "ump2"), ("ROHF", "romp2")):
    hf = row(reference, "sto3g.energy", "energy", "STO-3G", ["o2_triplet"], guess="minao")
    hf.systems[0].tiers = ["smoke", "acceptance"]
    _rows.append(Row(
        id=f"{method}.sto3g.energy",
        label=f"{method.upper()}/STO-3G energy",
        capability=f"post-hf.{method}.energy",
        task="energy",
        model={**hf.model, "correlation": "MP2", "frozen": 0, "conv_tol_grad": 1e-11, "diis_space": 12},
        systems=[*hf.systems, hydrated_oxygen()],
        participants=[p for p in hf.participants if p.backend == "cpu"],
        reference=hf.reference,
        checks=[
            Check(observable=name, unit="Ha", atol=1e-8 if name == "hf_energy_hartree" else 1e-6,
                  justification="Live PySCF triplet reference and doubles at the archived MP2 tolerances.")
            for name in ("hf_energy_hartree", "energy_hartree", "correlation_energy_hartree",
                         "opposite_spin_energy_hartree", "same_spin_energy_hartree")
        ],
    ))

SPEC = Method(id="open_shell_mp2", rows=_rows)

if __name__ == "__main__":
    from benchmarks.__main__ import method_main

    raise SystemExit(method_main(SPEC))
