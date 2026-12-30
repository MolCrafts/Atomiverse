"""Periodic Gaussian and plane-wave DFT."""

from atomiverse._binding import _cpp, require_domain

require_domain(__name__, "gpw")
GaussianBasis = _cpp.GaussianBasis
GaussianBasisSet = _cpp.GaussianBasisSet
GthNonlocalChannel = _cpp.GthNonlocalChannel
GthPotential = _cpp.GthPotential
Kind = _cpp.Kind
MonkhorstPack = _cpp.MonkhorstPack
KPointList = _cpp.KPointList
PlusU = _cpp.GpwPlusU
PlusUProjector = _cpp.GpwPlusUProjector
D3 = _cpp.GpwD3
D4 = _cpp.GpwD4
TS = _cpp.GpwTS
XDM = _cpp.GpwXDM
MBD = _cpp.GpwMBD
NonlocalCorrelation = _cpp.GpwNonlocalCorrelation
GapwAugmentation = _cpp.GapwAugmentation
GapwCenter = _cpp.GapwCenter
GapwKind = _cpp.GapwKind
GapwResult = _cpp.GapwResult
GapwRks = _cpp.GapwRks
GapwTerm = _cpp.GapwTerm
GapwXcCenter = _cpp.GapwXcCenter
GpwDft = _cpp.GpwDft
GpwMp2Result = _cpp.GpwMp2Result
GpwResult = _cpp.GpwResult
GpwRpaResult = _cpp.GpwRpaResult
Bands = _cpp.GpwBands
BandsResult = _cpp.GpwBandsResult
Dos = _cpp.GpwDos
DosResult = _cpp.GpwDosResult
integrate_dos_to = _cpp.integrate_gpw_dos_to
__all__ = [
    "D3",
    "D4",
    "MBD",
    "TS",
    "XDM",
    "Bands",
    "BandsResult",
    "Dos",
    "DosResult",
    "GapwAugmentation",
    "GapwCenter",
    "GapwKind",
    "GapwResult",
    "GapwRks",
    "GapwTerm",
    "GapwXcCenter",
    "GaussianBasis",
    "GaussianBasisSet",
    "GpwDft",
    "GpwMp2Result",
    "GpwResult",
    "GpwRpaResult",
    "GthNonlocalChannel",
    "GthPotential",
    "KPointList",
    "Kind",
    "MonkhorstPack",
    "NonlocalCorrelation",
    "PlusU",
    "PlusUProjector",
    "integrate_dos_to",
]
if hasattr(_cpp, "CudaGpwDft"):
    CudaGpwDft = _cpp.CudaGpwDft
    __all__.append("CudaGpwDft")
