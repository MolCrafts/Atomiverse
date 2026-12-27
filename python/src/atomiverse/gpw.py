"""Periodic closed-shell Γ-point Gaussian and plane-wave DFT."""

from atomiverse._binding import _cpp, require_domain

require_domain(__name__, "gpw")
Kind = _cpp.Kind
GpwDft = _cpp.GpwDft
GpwResult = _cpp.GpwResult
__all__ = ["Kind", "GpwDft", "GpwResult"]
if hasattr(_cpp, "CudaGpwDft"):
    CudaGpwDft = _cpp.CudaGpwDft
    __all__.append("CudaGpwDft")
