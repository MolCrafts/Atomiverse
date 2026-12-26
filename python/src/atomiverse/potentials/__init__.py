"""Real-space force-field evaluators (mirrors ``cpu/potentials/``).

LAMMPS-style split: ``pair`` / ``bond`` / ``angle`` / ``dihedral`` /
``improper`` submodules, prefix-stripped class names
(``potentials.pair.LJCut`` is the C++ ``cpu::PairLJCut``). The top-level
convenience names keep the LAMMPS compound spelling
(``atomiverse.PairLJCut``) and are the same classes.

Except for GbObc2.gamma (kJ/mol/nm²), every parameter is in the run's LAMMPS ``units`` style (``[energy]`` is
kcal/mol under ``real``, eV under ``metal``; ``[length]`` Å); nothing is
converted.
"""

from atomiverse._binding import _cpp, require_domain

require_domain(__name__, "potentials")

from atomiverse.potentials import angle, bond, dihedral, improper, pair

GbObc2 = _cpp.GbObc2

__all__ = ["GbObc2", "pair", "bond", "angle", "dihedral", "improper"]
