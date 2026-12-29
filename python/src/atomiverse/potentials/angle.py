"""Angle (3-body bonded) potentials — ``cpu/potentials/`` angle styles."""

from atomiverse._binding import _cpp

#: Harmonic angle V = K(theta - theta0)^2 —
#: ``cpu::AngleHarmonic(K [energy/rad²] per type, theta0 [rad] per type)``.
Harmonic = _cpp.AngleHarmonic

#: Cosine angle V = K(1 + cos theta) —
#: ``cpu::AngleCosine(K [energy] per type)`` / ``cuda::AngleCosine``.
Cosine = _cpp.AngleCosine

#: Squared cosine difference with per-type K [energy] and theta0 [rad].
CosineSquared = _cpp.AngleCosineSquared

Charmm = _cpp.AngleCharmm
Fourier = _cpp.AngleFourier
FourierSimple = _cpp.AngleFourierSimple
SDK = _cpp.AngleSDK
Table = _cpp.AngleTable

__all__ = ["SDK", "Charmm", "Cosine", "CosineSquared", "Fourier", "FourierSimple", "Harmonic", "Table"]

if hasattr(_cpp, "AngleClass2"):
    Class2 = _cpp.AngleClass2
    Class2Coeff = _cpp.AngleClass2Coeff
    __all__ += ["Class2", "Class2Coeff"]
