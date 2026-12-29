/// @file cpu/gpw/internal/gapw_xc.h
/// @brief One-center restricted PBE quadrature on electronic primitive products.
#pragma once

#include <span>
#include <utility>
#include <vector>

namespace ATV::cpu::gpw::internal
{
/// @brief Species tables shared by hard and soft densities and all centers of one kind.
class GapwXc
{
  public:
    /// @param shells Ordered spherical primitives (l, exponent in bohr^-2), s through f.
    /// @param points Gauss-Chebyshev radial grid size.
    GapwXc(std::span<const std::pair<int, double>> shells, int points);

    /// @brief Evaluate one unsigned branch and its discrete derivative in atomic units.
    /// @param density Spin-summed lower triangle in row order, m = 0,+1,-1,... .
    /// @param potential Matching triangle of the symmetric potential, without multiplicities.
    /// @param scratch Reusable thread-local workspace.
    /// @return Integrated branch energy in Ha.
    double evaluate(std::span<const double> density, std::span<double> potential, std::vector<double>& scratch) const;

  private:
    struct Coupling
    {
        int pair;
        int coefficient;
        double gaunt;
        double weight;
    };
    [[nodiscard]] double gaunt(int x, int y, int k) const;
    int pairs_ = 0;
    int modes_ = 0;
    int terms_ = 0;
    std::vector<double> inverse_radius_;
    std::vector<double> weights_;
    std::vector<double> angular_;
    std::vector<double> radial_;
    std::vector<Coupling> couplings_;
};
} // namespace ATV::cpu::gpw::internal
