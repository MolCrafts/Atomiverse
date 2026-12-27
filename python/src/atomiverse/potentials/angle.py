"""Angle (3-body bonded) potentials — ``cpu/potentials/`` angle styles."""

from atomiverse._binding import _cpp

#: Harmonic angle V = K(theta - theta0)^2 —
#: ``cpu::AngleHarmonic(K [energy/rad²] per type, theta0 [rad] per type)``.
Harmonic = _cpp.AngleHarmonic

#: Cosine angle V = K(1 + cos theta) — LAMMPS ``angle_style cosine``,
#: ``cpu::AngleCosine(K [energy] per type)`` / ``cuda::AngleCosine``.
Cosine = _cpp.AngleCosine

Charmm = _cpp.AngleCharmm
Fourier = _cpp.AngleFourier

__all__ = ["Harmonic", "Cosine", "Charmm", "Fourier"]

if hasattr(_cpp, "AngleClass2"):
    Class2 = _cpp.AngleClass2
    Class2Coeff = _cpp.AngleClass2Coeff
    __all__ += ["Class2", "Class2Coeff"]
