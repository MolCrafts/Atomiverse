"""Tag- and group-based collective variables and sampling biases."""

from ._binding import _cpp, has_domain, require_domain

require_domain(__name__, "path")

__all__ = [
    "OPES1D",
    "AngleCV",
    "CoordinationCV",
    "DihedralCV",
    "DistanceCV",
    "HarmonicBias",
    "HarmonicWindows",
    "Metadynamics",
    "Metadynamics1D",
    "MetadynamicsHistory1D",
    "RmsdCV",
]

CoordinationCV = _cpp.CoordinationCV
DistanceCV = _cpp.DistanceCV
AngleCV = _cpp.AngleCV
DihedralCV = _cpp.DihedralCV
RmsdCV = _cpp.RmsdCV
HarmonicBias = _cpp.HarmonicBias
HarmonicWindows = _cpp.HarmonicWindows
Metadynamics = _cpp.Metadynamics
Metadynamics1D = _cpp.Metadynamics1D
MetadynamicsHistory1D = _cpp.MetadynamicsHistory1D
OPES1D = _cpp.OPES1D

if has_domain("md"):
    ABF = _cpp.ABF
    __all__.append("ABF")
