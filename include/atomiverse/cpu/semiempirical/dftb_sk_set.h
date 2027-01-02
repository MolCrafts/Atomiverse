/// @file cpu/semiempirical/dftb_sk_set.h
/// @brief Built-in Slater-Koster parameter sets for DFTB.
#pragma once

namespace ATV::cpu::semiempirical
{

/// @brief Static SK parameter set for DFTB0, DFTB2 and DFTB3.
///
/// Hubbard derivatives \(U^{\mathrm d}\) and collinear spin constants \(W\)
/// are **not** part of the SK set: the caller gives them through
/// `DFTB3::set_hubbard_derivatives` and `DFTB2::set_spin`, both in Ha.
enum class DftbSkSet
{
    /// DFTB.org **mio-1-1** H/C/N/O: onsite energies, Hubbard U, the full
    /// two-centre SK grids and the spline repulsive, all transcribed from the
    /// released `.skf`
    /// (`basis_data/dftb_mio_sk_tables.h`).
    MioSketch = 0,
    /// DFTB.org 3ob-3-1 organic CHNO radial tables (static header).
    ThreeOb = 1,
};

} // namespace ATV::cpu::semiempirical
