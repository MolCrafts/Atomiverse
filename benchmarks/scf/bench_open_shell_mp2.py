"""All-electron UMP2 and diagonal-denominator ROHF MP2."""

from benchmarks.framework.specification import Check, Method, Row
from benchmarks.scf.dft import systems
from benchmarks.scf.hf import ethyl_water_chain, row

_rows = []
for reference, method in (("UHF", "ump2"), ("ROHF", "romp2")):
    for basis, slug, molecule in (
        ("STO-3G", "sto3g", "o2_triplet"),
        ("def2-TZVP", "tzvp", "ethyl"),
        ("def2-SVP", "svp", "ethyl_water7"),
    ):
        hf = row(reference, f"{slug}.energy", "energy", basis, [], guess="minao")
        system = ethyl_water_chain(systems("ethyl")[0]) if molecule == "ethyl_water7" else systems(molecule)[0]
        if molecule == "o2_triplet":
            system.tiers = ["smoke", "acceptance"]
        checks = [
            Check(observable=name, unit="Ha", atol=1e-8 if name == "hf_energy_hartree" else 1e-6,
                  justification="Live PySCF open-shell reference and doubles at the archived MP2 tolerances.")
            for name in ("hf_energy_hartree", "energy_hartree", "correlation_energy_hartree",
                         "opposite_spin_energy_hartree", "same_spin_energy_hartree")
        ]
        if reference == "UHF" and molecule == "o2_triplet":
            # All five tight oxygen pins are nonzero. Check adds atol and rtol,
            # so enforce the relative bound independently of the absolute caps.
            checks += [
                Check(observable=c.observable, unit=c.unit, atol=0, rtol=1e-9,
                      justification="Tight UHF orbital gradients in regressions/scf/mp2/REFERENCE.md.")
                for c in checks
            ]
        _rows.append(Row(
            id=f"{method}.{slug}.energy",
            label=f"{method.upper()}/{basis} energy",
            capability=f"post-hf.{method}.energy",
            task="energy",
            model={**hf.model, "correlation": "MP2", "frozen": 0, "conv_tol_grad": 1e-11, "diis_space": 12},
            systems=[system],
            participants=[p for p in hf.participants if p.backend == "cpu"],
            reference=hf.reference,
            checks=checks,
        ))

SPEC = Method(id="open_shell_mp2", rows=_rows)

if __name__ == "__main__":
    from benchmarks.__main__ import method_main

    raise SystemExit(method_main(SPEC))
