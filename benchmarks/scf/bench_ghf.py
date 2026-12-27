"""Real GHF energies and analytic forces for H2 and frustrated H3."""
from benchmarks.framework.specification import Method
from benchmarks.scf.hf import row

SPEC = Method(id="ghf", rows=[
    row("GHF", "sto3g.collapse.energy", "energy", "STO-3G", ["h2"]),
    row("GHF", "sto3g.noncollinear.energy", "energy", "STO-3G", ["h3_triangle"], neel=True),
    row("GHF", "def2svp.collapse.energy", "energy", "def2-SVP", ["h2"]),
    row("GHF", "sto3g.noncollinear.forces", "forces", "STO-3G", ["h3_triangle"], neel=True),
    row("GHF", "sto3g.collapse.forces", "forces", "STO-3G", ["h2_stretched"]),
])

if __name__ == "__main__":
    from benchmarks.__main__ import method_main
    raise SystemExit(method_main(SPEC))
