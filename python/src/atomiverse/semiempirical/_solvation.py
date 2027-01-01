"""Implicit solvent models for tight binding."""

from atomiverse._binding import _cpp

#: Analytical linearized Poisson-Boltzmann solvent for GFN1. Use a
#: lowercase fitted name, for example ``ALPB("water")`` or ``ALPB("acetone")``.
ALPB = _cpp.ALPB

#: CPCM-X in water at 298.15 K for GFN2.calc_energy.
CPCMX = _cpp.CPCMX

#: Select a fitted solvent by name for GFN2 or supply explicit cavity parameters for DFTB2.
GBSA = _cpp.GBSA

__all__ = ["ALPB", "CPCMX", "GBSA"]
