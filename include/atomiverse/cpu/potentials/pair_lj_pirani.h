/// @brief Improved Lennard-Jones interaction with a distance-dependent exponent.
#pragma once

#include <array>
#include <map>
#include <vector>

#include "atomiverse/cpu/potentials/internal/special_pair_rows.h"
#include "atomiverse/cpu/potentials/pair.h"

namespace ATV::cpu
{
/// @brief Pirani well with n(r) = beta + alpha (r/rm)^2 and attractive exponent gamma.
class PairLJPirani final : public PairPotential
{
  public:
    /// @brief Use one well for every pair, independent of type.
    /// @param alpha Dimensionless slope of n in squared reduced distance.
    /// @param beta Dimensionless intercept of n.
    /// @param gamma Positive dimensionless attractive exponent.
    /// @param rm Reference separation [length].
    /// @param epsilon Nonnegative well depth [energy].
    /// @param cutoff Interaction radius [length].
    /// @param shift Subtract the potential at the cutoff from the energy.
    /// @param special Dimensionless 1-2, 1-3 and 1-4 weights in [0,1].
    PairLJPirani(double alpha, double beta, double gamma, double rm, double epsilon, double cutoff, bool shift = false,
                 std::array<double, 3> special = {1, 1, 1});

    /// @brief Specify every unordered pair of zero-based atom types without mixing.
    /// @param coeffs Map (i,j) to alpha, beta, gamma, rm [length], epsilon [energy] and optional cutoff [length].
    /// @param cutoff Default interaction radius [length].
    /// @param shift Subtract each pair's cutoff energy.
    /// @param special Dimensionless 1-2, 1-3 and 1-4 weights in [0,1].
    PairLJPirani(const std::map<std::pair<int, int>, std::vector<double>>& coeffs, double cutoff, bool shift = false,
                 std::array<double, 3> special = {1, 1, 1});

    /// @brief Read each well in constructor order, including its resolved cutoff.
    /// @return Supplied type pairs (uniform well at (0,0)) with rm and cutoff in length units and epsilon in energy units.
    [[nodiscard]] const auto& coeffs() const { return coeffs_; }
    /// @brief Check whether each well is shifted at its cutoff.
    /// @return The requested shift flag, even when the energy offset vanishes.
    [[nodiscard]] bool shift() const { return shift_; }
    /// @brief Read the bonded-neighbor scaling factors.
    /// @return Dimensionless 1-2, 1-3 and 1-4 weights, in order.
    [[nodiscard]] const std::array<double, 3>& special() const { return weights_; }

    /// @brief Identify the potential.
    /// @return Pair style name.
    [[nodiscard]] std::string name() const override { return "lj/pirani"; }
    /// @brief Request stable type IDs for the table constructor.
    /// @return Required ghost fields.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
    /// @brief Reserve pair and topology storage.
    /// @param ctx Frame and runtime services.
    void build(const BuildContext& ctx) override;

  private:
    struct Entry
    {
        double alpha, beta, gamma, inv_rm2, epsilon, rc2, offset;
    };
    struct Kernel;
    void compute(const LaunchContext& ctx) override;

    std::vector<Entry> table_;
    std::size_t width_ = 0;
    std::array<double, 3> weights_;
    internal::SpecialPairRows special_;
    md::PairLoop loop_;
    std::map<std::pair<int, int>, std::vector<double>> coeffs_;
    bool shift_;
};
} // namespace ATV::cpu
