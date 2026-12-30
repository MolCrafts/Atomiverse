"""Dihedral (4-body bonded) potentials — ``cpu/potentials/`` dihedral styles."""

from atomiverse._binding import _cpp

#: Multi-harmonic (Ryckaert-Bellemans) dihedral V = Σₙ Cₙ cosⁿφ, φ being the
#: torsion angle about the central bond of the 4-tuple —
#: ``cpu::DihedralMultiHarmonic(Cn [energy] per dihedral type)``: one inner
#: sequence per type, its k-th entry multiplying cosᵏφ.
MultiHarmonic = _cpp.DihedralMultiHarmonic

#: CHARMM periodic torsion V = K(1 + cos(nφ − δ)) —
#: ``cpu::DihedralCharmm(K [energy] per type, n (int ≥ 1) per type,
#: delta [rad] per type)``. ``n`` is the number of minima per full turn, so
#: n = 3 is the threefold barrier of an sp3-sp3 bond and δ shifts where those
#: minima sit. Optional weights per type and cutoff-free LJTypeCoeff rows
#: add LJ and Coulomb terms to pair energy. Exclude ordinary 1-4 pairs.
Charmm = _cpp.DihedralCharmm

#: Exponential shifted cosine with depth umin [energy], phase phi0 [rad]
#: and dimensionless shape a per type. Zero shape gives a shifted cosine.
CosineShiftExp = _cpp.DihedralCosineShiftExp

#: Restricted torsion K(cos φ − cos φ₀)² / sin² φ, K [energy] and phi0 [rad] per type.
CosineSquaredRestricted = _cpp.DihedralCosineSquaredRestricted

#: One periodic term with amplitude K [energy], multiplicity n (0..6)
#: and phase delta [rad].
TorsionTerm = _cpp.TorsionTerm

#: Multi-term periodic torsion. Supply one sequence of TorsionTerm objects
#: per dihedral type_id. Use an empty sequence for an unused type.
Fourier = _cpp.DihedralFourier

#: Guo–Thirumalai signed torsion with per-type energies A, B and C.
Helix = _cpp.DihedralHelix

#: Signed proper torsion K (φ − φ₀)² per type, with a one-turn correction.
Quadratic = _cpp.DihedralQuadratic

#: C [energy] times three factors offset - cos(multiplier * (angle - shift)).
#: Supply (C, K, a, u, L, b, v, M, c, w) with a, b and c in radians.
SphericalTerm = _cpp.SphericalTerm

#: Ordered torsion and both interior bends, one sequence of terms per type_id.
Spherical = _cpp.DihedralSpherical

#: Periodic linear or cubic energy and torque samples per type (rad, energy, energy/rad).
#: For an empty torque row, linear mode uses centered differences on the uniform grid.
#: Spline mode uses the negative derivative of the periodic energy spline.
Table = _cpp.DihedralTable

#: Table weighted by both bends. K is dimensionless and both thresholds are in radians.
TableCut = _cpp.DihedralTableCut

__all__ = [
    "Charmm",
    "CosineShiftExp",
    "CosineSquaredRestricted",
    "Fourier",
    "Helix",
    "MultiHarmonic",
    "Quadratic",
    "Spherical",
    "SphericalTerm",
    "Table",
    "TableCut",
    "TorsionTerm",
]

if hasattr(_cpp, "DihedralClass2"):
    Class2 = _cpp.DihedralClass2
    Class2Coeff = _cpp.DihedralClass2Coeff
    __all__ += ["Class2", "Class2Coeff"]
