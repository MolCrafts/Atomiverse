"""Bond (2-body bonded) potentials — ``cpu/potentials/`` bond styles."""

from atomiverse._binding import _cpp

#: Harmonic bond V = K(r - r0)^2 —
#: ``cpu::BondHarmonic(K [energy/length²] per type, r0 [length] per type)``.
Harmonic = _cpp.BondHarmonic

#: Harmonic stretch from each bond's own initial distance, K in energy/length².
HarmonicRestrain = _cpp.BondHarmonicRestrain

#: Shift the energy to zero at rc and optionally deactivate bonds beyond rc.
HarmonicShift = _cpp.BondHarmonicShift

#: Pure FENE spring with per-type K and R0. Raises at r >= R0.
#: Supply epsilon and sigma together to construct a zero-offset FeneExpand
#: with a bonded WCA core and the expanded spring's stretch limits.
Fene = _cpp.BondFene

#: FENE spring and bonded WCA core with K, R0, epsilon and sigma per bond type.
#: Supply delta to shift both terms to signed r - delta. The default offset is zero.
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

#: Nonlinear spring with energy scale epsilon and lengths r0 and lambda_ per type.
Nonlinear = _cpp.BondNonlinear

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
    "Nonlinear",
    "SquaredDistance",
    "Table",
]

if hasattr(_cpp, "BondClass2"):
    Class2 = _cpp.BondClass2
    Class2Coeff = _cpp.BondClass2Coeff
    __all__ += ["Class2", "Class2Coeff"]
