"""Real-space force-field evaluators (mirrors ``cpu/potentials/``).

Split by kind: ``pair`` / ``bond`` / ``angle`` / ``dihedral`` /
``improper`` submodules, prefix-stripped class names
(``potentials.pair.LJCut`` is the C++ ``cpu::PairLJCut``). The top-level
convenience names keep the compound spelling
(``atomiverse.potentials.pair.LJCut``) and are the same classes.

Parameters use the run's units (kcal/mol under ``real``, eV under
``metal``, and Å for length in both). The ACE coefficient ``gamma`` of
``GbHct``, ``GbN``, ``GbObc1`` and ``GbObc2`` always uses kJ/mol/nm².
"""

from atomiverse._binding import _cpp, require_domain

require_domain(__name__, "potentials")

from atomiverse.potentials import angle, bond, dihedral, improper, pair

DispersionD3 = _cpp.DispersionD3
ADP = _cpp.ADP
AGNI = _cpp.AGNI
EAM = _cpp.EAM
GbHct = _cpp.GbHct
GbN = _cpp.GbN
GbN2 = _cpp.GbN2
GbObc1 = _cpp.GbObc1
GbObc2 = _cpp.GbObc2
PbMolecular = _cpp.PbMolecular
PbSphere = _cpp.PbSphere
REBO = _cpp.REBO
ReaxFFBonds = _cpp.ReaxFFBonds
StillingerWeber = _cpp.StillingerWeber
Tersoff = _cpp.Tersoff
TersoffModified = _cpp.TersoffModified
UF3 = _cpp.UF3

__all__ = [
    "ADP",
    "AGNI",
    "EAM",
    "REBO",
    "UF3",
    "DispersionD3",
    "GbHct",
    "GbN",
    "GbN2",
    "GbObc1",
    "GbObc2",
    "PbMolecular",
    "PbSphere",
    "ReaxFFBonds",
    "StillingerWeber",
    "Tersoff",
    "TersoffModified",
    "angle",
    "bond",
    "dihedral",
    "improper",
    "pair",
]
