"""Periodic Gaussian and plane-wave DFT."""

from atomiverse._binding import _cpp, require_domain

require_domain(__name__, "gpw")
Kind = _cpp.Kind
GpwDft = _cpp.GpwDft
if hasattr(_cpp, "CudaGpwDft"):
    CudaGpwDft = _cpp.CudaGpwDft
GpwResult = _cpp.GpwResult
Bands = _cpp.GpwBands
BandsResult = _cpp.GpwBandsResult
Dos = _cpp.GpwDos
DosResult = _cpp.GpwDosResult
integrate_dos_to = _cpp.integrate_gpw_dos_to
__all__ = [
    "Kind",
    "GpwDft",
    "GpwResult",
    "Bands",
    "BandsResult",
    "Dos",
    "DosResult",
    "integrate_dos_to",
]
if hasattr(_cpp, "CudaGpwDft"):
    __all__.append("CudaGpwDft")
