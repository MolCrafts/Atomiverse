"""Restricted B2PLYP energy including the post-SCF correction."""

from benchmarks.framework.specification import Method
from benchmarks.scf.dft import row
from benchmarks.scf.hf import eight_water_chain

energy = row("RKS", "B2PLYP", "double_hybrid", ["water", "water_chain16"])
energy.systems.insert(1, eight_water_chain())
SPEC = Method(id="b2plyp", rows=[energy])
