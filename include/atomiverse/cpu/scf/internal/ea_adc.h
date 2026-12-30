#pragma once

#include "atomiverse/cpu/scf/adc.h"
#include <numbers>
#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::scf::internal
{

// S²=2I-P, where P interchanges the two particles. S acts as 1 on
// symmetric pairs (including equal indices), sqrt(3) on antisymmetric ones.
constexpr double ea_metric(double xy, double yx) { return xy + (std::numbers::sqrt3 - 1) * 0.5 * (xy - yx); }

/// Strict EA operator and transition moments in orthonormal coordinates.
class EaAdc
{
  public:
    using Matrix = xt::xtensor<double, 2>;
    using Tensor = xt::xtensor<double, 4>;

    /// g(p,q,a,i) = (pq|ai), with a virtual and i occupied.
    EaAdc(const Tensor& g, const Tensor& t2, const xt::xtensor<double, 1>& eps);

    /// Apply the symmetric operator to a panel of column vectors.
    void apply(const double* x, double* y, int count) const;
    /// Spin-summed pole strengths for orthonormal Ritz vectors (one per row).
    [[nodiscard]] std::vector<double> strengths(const Matrix& vectors) const;
    /// Lowest signed energies and paired strengths.
    [[nodiscard]] EAADC2Result solve(int count) const;

  private:
    /// The same roots by diagonalization of the whole matrix.
    [[nodiscard]] EAADC2Result solve_dense_(int count) const;
    /// The first `count` doubles coordinates whose diagonal is below `cutoff`.
    [[nodiscard]] std::vector<int> low_doubles_(double cutoff, int count) const;
    /// Singles and the doubles below `cutoff` (`size` rows, lower triangle),
    /// with the other doubles eliminated at `shift`. `scaled` receives their
    /// coupling over D - shift.
    [[nodiscard]] Matrix shifted_schur_(double shift, double cutoff, int size, Matrix& scaled) const;

    int o_, v_, n_;
    Matrix singles_, coupling_, occupied_, virtual_;
    std::vector<double> diagonal_;
};

/// Spin-summed squared orbital projections for a panel of orthonormal roots.
std::vector<double> ea_strengths(const EaAdc::Matrix& occupied, const EaAdc::Matrix& particles,
                                 const EaAdc::Matrix& vectors);
} // namespace ATV::cpu::scf::internal
