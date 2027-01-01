/// @file cpu/semiempirical/dftb_dispersion.h
/// @brief D3 and D4 dispersion parameters for DFTB.
#pragma once

#include <optional>

namespace ATV::cpu::semiempirical
{

/// @brief D3(BJ) dispersion correction of `DFTB2`, with the published
///        DFTB3-D3(BJ) damping as the default.
struct DftbD3
{
    /// @brief Sum over the images of a fully periodic cell, including triclinic cells. False treats the
    ///        atoms as an isolated cluster.
    bool periodic = false;
    /// @brief Include the Axilrod–Teller–Muto triples (s9 = 1).
    bool three_body = false;
    /// @brief Pair cutoff [Å].
    ///
    /// A cluster retains every two-body term only when the cutoff covers
    /// all pair distances. Coordination numbers and each of the three
    /// Axilrod–Teller–Muto edges use the smaller of this cutoff and 40 Bohr.
    /// Match the reference cutoff when comparing lattice sums.
    double cutoff = 49.84849326866401;
    /// @brief C6 scale (dimensionless).
    double s6 = 1.0;
    /// @brief C8 scale (dimensionless).
    double s8 = 0.5883;
    /// @brief Becke–Johnson steepness (dimensionless).
    double a1 = 0.5719;
    /// @brief Becke–Johnson offset [Bohr].
    double a2 = 3.6017;
};

/// @brief Molecular D4(BJ) with EEQ2019 charges constrained to the molecular charge.
///
/// Unspecified coefficients take the mio or 3ob fit for the selected terms
/// (DOI 10.1063/1.5143190). Coordination, pair and triple cutoffs are
/// 30, 60 and 40 Bohr. The EEQ Coulomb matrix has no distance cutoff.
struct DftbD4
{
    bool three_body = false;  ///< Include neutral Axilrod-Teller-Muto triples (s9 = 1).
    double s6 = 1.;           ///< C6 scale (dimensionless).
    std::optional<double> s8; ///< C8 scale (dimensionless).
    std::optional<double> a1; ///< BJ radius scale (dimensionless).
    std::optional<double> a2; ///< BJ radius offset [Bohr].
};

} // namespace ATV::cpu::semiempirical
