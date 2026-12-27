"""Unrestricted HF with explicitly distinct MINAO and Hcore O2 branches."""
from benchmarks.framework.specification import Method
from benchmarks.scf.hf import row

# Match the determinant in regressions/scf/uhf/oh-chain.
oh16 = row("UHF", "def2svp.minao.spin_square", "spin_square", "def2-SVP", ["oh16"], guess="minao")
oh16.model.update(max_cycle=400, init_guess_breaksym=0, direct_scf_tol=1e-16, max_memory=4000)

SPEC = Method(id="uhf", rows=[
    row("UHF", "sto3g.minao.energy", "energy", "STO-3G", ["h2_plus", "o2_triplet"], guess="minao"),
    row("UHF", "sto3g.minao.forces", "forces", "STO-3G", ["h2_plus", "o2_triplet"], guess="minao"),
    row("UHF", "sto3g.hcore.energy", "energy", "STO-3G", ["o2_triplet"], guess="hcore"),
    row("UHF", "sto3g.hcore.forces", "forces", "STO-3G", ["o2_triplet"], guess="hcore"),
    row("UHF", "def2svp.energy", "energy", "def2-SVP", ["o2_triplet"], guess="minao"),
    row("UHF", "def2svp.forces", "forces", "def2-SVP", ["o2_triplet"], guess="minao"),
    row("UHF", "sto3g.minao.spin_square", "spin_square", "STO-3G",
        ["h2", "h2_plus", "oh", "o2_triplet"], guess="minao"),
    row("UHF", "sto3g.broken.spin_square", "spin_square", "STO-3G", ["h2_broken"]),
    oh16,
])

if __name__ == "__main__":
    from benchmarks.__main__ import method_main
    raise SystemExit(method_main(SPEC))
