/// @brief Morse well with the cutoff tangent subtracted.
#pragma once

#include <array>
#include <map>
#include <vector>

#include "atomiverse/cpu/potentials/internal/special_pair_rows.h"
#include "atomiverse/cpu/potentials/pair.h"

namespace ATV::cpu
{
/// @brief Force-shifted Morse interaction with continuous energy and force at each cutoff.
class PairMorseSmoothLinear final : public PairPotential
{
  public:
    /// @brief Use one Morse well for all pairs, independent of atom type.
    /// @param D Nonnegative bare well depth [energy].
    /// @param alpha Positive inverse width [1/length].
    /// @param r0 Positive minimum separation of the unshifted well [length].
    /// @param cutoff Positive interaction radius [length].
    /// @param special Dimensionless 1-2, 1-3 and 1-4 weights in [0,1].
    PairMorseSmoothLinear(double D, double alpha, double r0, double cutoff, std::array<double, 3> special = {1, 1, 1});

    /// @brief Specify all unordered zero-based type pairs without mixing.
    /// @param coeffs Map (i,j) to D [energy], alpha [1/length], r0 [length] and optional cutoff [length].
    /// @param cutoff Default interaction radius [length].
    /// @param special Dimensionless 1-2, 1-3 and 1-4 weights in [0,1].
    PairMorseSmoothLinear(const std::map<std::pair<int, int>, std::vector<double>>& coeffs, double cutoff,
                          std::array<double, 3> special = {1, 1, 1});

    /// @brief Read the supplied wells, with the uniform well at (0,0).
    /// @return Rows in constructor order and run units, including resolved cutoffs.
    [[nodiscard]] const auto& coeffs() const { return coeffs_; }
    /// @brief Read bonded-neighbor scaling.
    /// @return Dimensionless weights in 1-2, 1-3 and 1-4 order.
    [[nodiscard]] const auto& special() const { return weights_; }
    /// @brief Identify this pair potential.
    /// @return Pair style name.
    [[nodiscard]] std::string name() const override { return "morse/smooth/linear"; }
    /// @brief Request stable type IDs only for typed coefficients.
    /// @return Required ghost fields.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
    /// @brief Reserve neighbor and special-pair scratch.
    /// @param ctx Frame and runtime services.
    void build(const BuildContext& ctx) override;

  private:
    struct Entry
    {
        double depth, alpha, r0, cutoff, cutoff_sq, amplitude, offset, slope;
    };
    struct Kernel;
    void compute(const LaunchContext& ctx) override;

    std::map<std::pair<int, int>, std::vector<double>> coeffs_;
    std::vector<Entry> table_;
    std::size_t width_ = 0;
    std::array<double, 3> weights_;
    internal::SpecialPairRows special_;
    md::PairLoop loop_;
};
} // namespace ATV::cpu
