"""Angle (3-body bonded) potentials — ``cpu/potentials/`` angle styles."""

from atomiverse._binding import _cpp

#: Harmonic angle V = K(theta - theta0)^2 —
#: ``cpu::AngleHarmonic(K [energy/rad²] per type, theta0 [rad] per type)``.
Harmonic = _cpp.AngleHarmonic

#: Cosine angle V = K(1 + cos theta) —
#: ``cpu::AngleCosine(K [energy] per type)`` / ``cuda::AngleCosine``.
Cosine = _cpp.AngleCosine

#: Periodic bend plus one damped Buckingham interaction per angle.
CosineBuck6D = _cpp.AngleCosineBuck6D

#: Periodic bend with per-type scale C [energy], sign B and positive multiplicity n.
CosinePeriodic = _cpp.AngleCosinePeriodic

#: Displaced cosine with per-type depth (shift) or amplitude (delta) and theta0 [rad].
CosineShift = _cpp.AngleCosineShift

#: Exponentially shaped bend with per-type Umin [energy], theta0 [rad] and signed a.
CosineShiftExp = _cpp.AngleCosineShiftExp

#: Squared cosine difference with per-type K [energy] and theta0 [rad].
CosineSquared = _cpp.AngleCosineSquared

#: Restricted squared cosine with per-type K [energy] and theta0 [rad].
CosineSquaredRestricted = _cpp.AngleCosineSquaredRestricted

#: Ordered stretch–stretch and stretch–bend couplings, with theta0 in radians.
Cross = _cpp.AngleCross

#: Permanent dipole restraint on ordered (dipole, reference, dummy) triples.
Dipole = _cpp.AngleDipole

Charmm = _cpp.AngleCharmm
Fourier = _cpp.AngleFourier
FourierSimple = _cpp.AngleFourierSimple
Gaussian = _cpp.AngleGaussian
MM3 = _cpp.AngleMM3
NanotubeBend = _cpp.AngleNanotubeBend
SDK = _cpp.AngleSDK
Table = _cpp.AngleTable
WormLikeChain = _cpp.AngleWormLikeChain

__all__ = [
    "MM3",
    "SDK",
    "Charmm",
    "Cosine",
    "CosineBuck6D",
    "CosinePeriodic",
    "CosineShift",
    "CosineShiftExp",
    "CosineSquared",
    "CosineSquaredRestricted",
    "Cross",
    "Dipole",
    "Fourier",
    "FourierSimple",
    "Gaussian",
    "Harmonic",
    "NanotubeBend",
    "Table",
    "WormLikeChain",
]

if hasattr(_cpp, "AngleClass2"):
    #: Ordered class-II bends with independent bond-bond and bond-angle references.
    Class2 = _cpp.AngleClass2
    #: Supply theta0 in radians. Keyword-only k5 and k6 default to zero (quartic).
    Class2Coeff = _cpp.AngleClass2Coeff
    __all__ += ["Class2", "Class2Coeff"]
