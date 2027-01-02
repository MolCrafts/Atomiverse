"""Boundary, sampling and Hamiltonian parameters for tight binding."""

from atomiverse._binding import _cpp

#: Published 3ob-3-1 Hubbard derivatives [Ha], indexed by atomic number.
k3obHubbardDerivsHa = _cpp.k3obHubbardDerivsHa

#: Cluster vs lattice Hamiltonian of the frame. These are
#: different Hamiltonians, not an approximation of one another: a large empty
#: box is NOT a way to get an isolated molecule once γ is Ewald-summed.
DftbBoundary = _cpp.DftbBoundary

#: Slater-Koster set (``mio`` or ``threeob``). DFTB0 defaults to mio.
#: Pass the set first to DFTB2 and DFTB3.
DftbSkSet = _cpp.DftbSkSet

#: For on-site cubic terms only, call method.set_third_order(DftbThirdOrder.diagonal).
DftbThirdOrder = _cpp.DftbThirdOrder

#: Directory of simple A-B.skf tables for a complete subset of H(s), C/N/O(s,p).
#: Both directions and self pairs need spline repulsion. The set owns the data.
#: Use DFTB2(sk_set=SlaterKosterSet(directory), boundary=DftbBoundary.cluster).
SlaterKosterSet = _cpp.SlaterKosterSet

#: D3(BJ) dispersion parameters for ``DFTB2.set_dispersion`` and ``DFTB3.set_dispersion``.
DftbD3 = _cpp.DftbD3

#: Molecular D4(BJ) dispersion parameters for ``DFTB2.set_dispersion``.
DftbD4 = _cpp.DftbD4

#: Shell integrals [Ha] for the on-site correction in clusters and Gamma cells.
DftbOnsiteIntegral = _cpp.DftbOnsiteIntegral

#: Regular k-point mesh for periodic DFTB calculations.
MonkhorstPack = _cpp.MonkhorstPack
#: Explicit fractional reciprocal coordinates and relative weights.
KPointList = _cpp.KPointList

#: One element's shell-resolved collinear spin constants \(W^A_{ll'}\) [Ha].
DftbSpinConstant = _cpp.DftbSpinConstant

#: Published PBE collinear spin-constant table [Ha] (Köhler).
#: Give it to ``DFTB2.set_spin`` or ``DFTB3.set_spin`` for open shells or
#: triplet response. The table is used only when supplied.
kDftbSpinConstantsPbeHa = _cpp.kDftbSpinConstantsPbeHa

#: LDA-functional collinear spin constants [Ha]. Not a default.
kDftbSpinConstantsLdaHa = _cpp.kDftbSpinConstantsLdaHa

__all__ = [
    "DftbBoundary",
    "DftbD3",
    "DftbD4",
    "DftbOnsiteIntegral",
    "DftbSkSet",
    "DftbSpinConstant",
    "DftbThirdOrder",
    "KPointList",
    "MonkhorstPack",
    "SlaterKosterSet",
    "k3obHubbardDerivsHa",
    "kDftbSpinConstantsLdaHa",
    "kDftbSpinConstantsPbeHa",
]
