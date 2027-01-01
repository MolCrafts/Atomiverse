"""Implicit solvent models for tight binding."""

from atomiverse._binding import _cpp

#: Analytical linearized Poisson-Boltzmann solvent for GFN1. Use a
#: lowercase fitted name, for example ``ALPB("water")`` or ``ALPB("acetone")``.
ALPB = _cpp.ALPB

#: Molecular reaction field and surface parameters for ``DFTB2.set_solvation``.
GBSA = _cpp.GBSA

__all__ = ["ALPB", "GBSA"]
