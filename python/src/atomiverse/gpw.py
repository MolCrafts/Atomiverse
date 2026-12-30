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
XDMReference = _cpp.GpwXDMReference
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
G0W0Exchange = _cpp.G0W0Exchange
GpwG0W0Result = _cpp.GpwG0W0Result
GpwMp2Result = _cpp.GpwMp2Result
GpwResult = _cpp.GpwResult
GpwRpaResult = _cpp.GpwRpaResult
Bands = _cpp.GpwBands
BandsResult = _cpp.GpwBandsResult
BerryPolarization = _cpp.GpwBerryPolarization
BerryPolarizationResult = _cpp.GpwBerryPolarizationResult
Dos = _cpp.GpwDos
DosResult = _cpp.GpwDosResult
PeriodicWannier = _cpp.GpwPeriodicWannier
PeriodicWannierResult = _cpp.GpwPeriodicWannierResult
integrate_dos_to = _cpp.integrate_gpw_dos_to
__all__ = [
    "D3",
    "D4",
    "MBD",
    "TS",
    "XDM",
    "Bands",
    "BandsResult",
    "BerryPolarization",
    "BerryPolarizationResult",
    "Dos",
    "DosResult",
    "G0W0Exchange",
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
    "GpwG0W0Result",
    "GpwMp2Result",
    "GpwResult",
    "GpwRpaResult",
    "GthNonlocalChannel",
    "GthPotential",
    "KPointList",
    "Kind",
    "MonkhorstPack",
    "NonlocalCorrelation",
    "PeriodicWannier",
    "PeriodicWannierResult",
    "PlusU",
    "PlusUProjector",
    "XDMReference",
    "integrate_dos_to",
]
if hasattr(_cpp, "CudaGpwDft"):
    CudaGpwDft = _cpp.CudaGpwDft
    __all__.append("CudaGpwDft")
