"""Improper (4-body out-of-plane) potentials — ``cpu/potentials/``.

The fourth bonded category beside :mod:`~atomiverse.potentials.bond`,
:mod:`~atomiverse.potentials.angle` and
:mod:`~atomiverse.potentials.dihedral`. An *improper* is a 4-tuple that is
not a chain: it measures how far a centre has buckled out of the plane of
its three neighbours, which is what keeps an sp2 centre or an aromatic ring
flat. It travels in its own ``impropers`` block of the frame, separate from
``dihedrals``.
"""

from atomiverse._binding import _cpp

#: Harmonic improper V = K(chi - chi0)^2 —
#: ``cpu::ImproperHarmonic(K [energy/rad²] per type, chi0 [rad] per type)``,
#: where chi is signed in [−π, π] and the displacement is unwrapped.
#: Conventions with an unsigned angle differ for chi0 ≠ 0.
Harmonic = _cpp.ImproperHarmonic

#: Amber/GAFF improper V = K(1 + d cos(n phi)), d = ±1 —
#: ``cpu::ImproperCvff(K [energy] per type, d per type, n per type)``.
#: phi is the torsion angle of the improper 4-tuple
#: in its frame order; Amber puts the central atom third. Local runs only —
#: not carried by the MPI task wire.
Cvff = _cpp.ImproperCvff

#: K2 d² + K4 d⁴ for the distance of atom A to the plane BCD.
#: Tables use raw type IDs and run energy/length² and energy/length⁴.
Distance = _cpp.ImproperDistance

#: Harmonic in the signed height of I above JKL or in its square.
DistanceHarmonic = _cpp.ImproperDistanceHarmonic

#: Mean of three harmonic inversion energies about the first atom.
InversionHarmonic = _cpp.ImproperInversionHarmonic

#: Ordered I,J,K,L umbrella. IL leaves the IJK plane about I.
Umbrella = _cpp.ImproperUmbrella

__all__ = ["Cvff", "Distance", "DistanceHarmonic", "Harmonic", "InversionHarmonic", "Umbrella"]

if hasattr(_cpp, "ImproperClass2"):
    Class2 = _cpp.ImproperClass2
    Class2Coeff = _cpp.ImproperClass2Coeff
    __all__ += ["Class2", "Class2Coeff"]
