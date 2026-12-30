#pragma once

#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/dense_matrix.h"
#include <span>
#include <vector>

namespace ATV::cpu
{
class Frame;
namespace scf
{
/// @brief Least-squares transfer of molecular orbitals between Gaussian AO spaces.
class OrbitalProjection
{
  public:
    /// @brief Raw dimensionless coefficients and ranks of the two retained spaces.
    struct Result
    {
        RealMatrix coefficients; ///< Target AO rows, one column per input orbital.
        int target_rank;         ///< Number of target overlap eigenvalues strictly above threshold.
        int projected_rank;      ///< Numerical rank of the projected columns in the target metric.
    };

    /// @brief Specify the two AO conventions and target eigenvalue cutoff.
    /// @param source_basis Basis of the supplied coefficients.
    /// @param target_basis Basis of the projected coefficients.
    /// @param threshold Nonnegative, dimensionless absolute overlap cutoff.
    OrbitalProjection(BasisSet source_basis, BasisSet target_basis, double threshold = 1e-6);

    /// @brief Basis of the input columns.
    [[nodiscard]] BasisSet source_basis() const { return source_; }
    /// @brief Basis of the output columns.
    [[nodiscard]] BasisSet target_basis() const { return target_; }
    /// @brief Absolute dimensionless cutoff for the target overlap.
    [[nodiscard]] double threshold() const { return threshold_; }

    /// @brief Integrate in common laboratory axes without fitting the geometry.
    /// @param source Source centers in Frame length units (default Å).
    /// @param target Target centers in Frame length units (default Å).
    /// @return Dimensionless target-by-source AO overlap, row-major.
    [[nodiscard]] xt::xtensor<double, 2> cross_overlap(const Frame& source, const Frame& target) const;

    /// @brief Project a single orbital block without renormalizing the columns.
    /// @param source Source centers in Frame length units (default Å).
    /// @param target Target centers in Frame length units (default Å).
    /// @param coefficients Dimensionless source AO by orbital matrix.
    /// @return Raw coefficients and ranks, including all input columns on rank loss.
    [[nodiscard]] Result project(const Frame& source, const Frame& target, const RealMatrix& coefficients) const;

    /// @brief Project independent blocks with a shared target factorization.
    /// @param source Source centers in Frame length units (default Å).
    /// @param target Target centers in Frame length units (default Å).
    /// @param blocks Dimensionless source AO by orbital matrices, e.g. alpha and beta.
    /// @return One result per block in input order.
    [[nodiscard]] std::vector<Result> project(const Frame& source, const Frame& target,
                                              std::span<const RealMatrix> blocks) const;

  private:
    BasisSet source_;
    BasisSet target_;
    double threshold_;
};
} // namespace scf
} // namespace ATV::cpu
