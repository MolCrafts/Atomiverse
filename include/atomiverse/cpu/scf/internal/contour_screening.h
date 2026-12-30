/// @file cpu/scf/internal/contour_screening.h
/// @brief Private screened Coulomb contractions for molecular contour deformation.
#pragma once

#include <complex>
#include <optional>
#include <span>
#include <vector>

#include "atomiverse/cpu/scf/dense_matrix.h"

namespace ATV::cpu::scf::internal
{

/// Columns of X are occupied–virtual pairs, columns of B are target–MO pairs.
/// Both use the same whitened auxiliary basis.
class ContourScreening
{
  public:
    ContourScreening(RealMatrix x, RealMatrix b, std::vector<double> gaps);

    /// Correlation part of W(iν) for all target pairs [Ha].
    void imaginary(double nu, std::span<double> values) const;

    /// Signed residue [Ha] for a single pair, zero outside the open contour.
    [[nodiscard]] std::complex<double> residue(int pair, double energy, double mu, double pole, double eta);

  private:
    using Complex = std::complex<double>;
    void factor_residues(double eta);

    std::optional<double> factored_eta_;
    std::vector<Complex> scale_, schur_, vectors_, diagonal_, source_, projected_;
    std::vector<double> gaps_;
    RealMatrix x_;
    RealMatrix gram_;
    RealMatrix pairs_;
};

} // namespace ATV::cpu::scf::internal
