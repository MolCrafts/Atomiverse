"""Bond (2-body bonded) potentials — ``cpu/potentials/`` bond styles."""

from atomiverse._binding import _cpp

#: Harmonic bond V = K(r - r0)^2 —
#: ``cpu::BondHarmonic(K [energy/length²] per type, r0 [length] per type)``.
Harmonic = _cpp.BondHarmonic

#: Harmonic stretch from each bond's own initial distance, K in energy/length².
HarmonicRestrain = _cpp.BondHarmonicRestrain

#: Shift the energy to zero at rc and optionally deactivate bonds beyond rc.
HarmonicShift = _cpp.BondHarmonicShift

#: Kremer-Grest FENE bond U = −½KR₀²ln(1 − (r/R₀)²) —
#: ``cpu::BondFene(K [energy/length²] per type, R0 [length] per type)``. Finitely
#: extensible and loud about it: a bond at or beyond R₀ raises
#: ``RuntimeError`` from ``run()`` rather than reporting an infinite energy.
#: Normally paired with :data:`atomiverse.potentials.pair.WCA`, which is what
#: keeps polymer chains from crossing through each other.
Fene = _cpp.BondFene

#: Expanded FENE with a built-in repulsive LJ core at signed r - delta.
FeneExpand = _cpp.BondFeneExpand

#: FENE with an unshifted n–m core truncated at its minimum.
FeneNM = _cpp.BondFeneNM

#: Gaussian-mixture free energy, one (T, [(A, w, r0), ...]) row per raw bond type.
Gaussian = _cpp.BondGaussian

#: MM3 stretch with K [energy/length²] and r0 [length] per raw bond type.
MM3 = _cpp.BondMM3

#: Unshifted Morse bonds, one (D0, alpha, r0) row per bond type.
Morse = _cpp.BondMorse

#: Axial stretch per raw type, with carbon (n, m, r0) or custom (K, r0) rows.
NanotubeStretch = _cpp.BondNanotubeStretch

#: Harmonic in squared distance, K(r² − r₀²)², with any quarter factor included in K.
SquaredDistance = _cpp.BondSquaredDistance

#: Independent linear or clamped spline lookup of energy and signed radial force per raw type.
Table = _cpp.BondTable

__all__ = [
    "MM3",
    "Fene",
    "FeneExpand",
    "FeneNM",
    "Gaussian",
    "Harmonic",
    "HarmonicRestrain",
    "HarmonicShift",
    "Morse",
    "NanotubeStretch",
    "SquaredDistance",
    "Table",
]

if hasattr(_cpp, "BondClass2"):
    Class2 = _cpp.BondClass2
    Class2Coeff = _cpp.BondClass2Coeff
    __all__ += ["Class2", "Class2Coeff"]
