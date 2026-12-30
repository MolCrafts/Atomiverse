/// @brief Scaled Uhlenbeck–Ford reference fluid.
#pragma once

#include <array>
#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "atomiverse/cpu/component/pair_evaluator.h"
#include "atomiverse/cpu/potentials/internal/special_pair_rows.h"

namespace ATV::cpu
{
/// @brief Repulsive pair energy −ε log(1 − exp(−r²/σ²)) inside a strict cutoff.
class PairUhlenbeckFord final : public PairPotential
{
  public:
    /// @brief Unordered zero-based type pairs mapped to ε, σ and optional radius.
    using Coeffs = std::map<std::pair<int, int>, std::vector<double>>;

    /// @brief Apply one interaction to all types.
    /// @param epsilon Nonnegative strength [energy].
    /// @param sigma Positive range [length].
    /// @param cutoff Positive interaction radius [length].
    /// @param shift Subtract the energy at the cutoff.
    /// @param special Dimensionless 1-2, 1-3 and 1-4 weights in [0,1].
    PairUhlenbeckFord(double epsilon, double sigma, double cutoff, bool shift = false,
                      std::array<double, 3> special = {1, 1, 1});

    /// @brief Mix missing cross strengths, ranges and radii geometrically.
    /// @param coeffs Supply each diagonal from type zero and optional overrides.
    /// Each row holds ε [energy], σ [length] and optionally a cutoff [length].
    /// @param cutoff Default interaction radius [length].
    /// @param shift Subtract each pair's energy at its cutoff.
    /// @param special Dimensionless 1-2, 1-3 and 1-4 weights in [0,1].
    PairUhlenbeckFord(const Coeffs& coeffs, double cutoff, bool shift = false,
                      std::array<double, 3> special = {1, 1, 1});

    /// @brief Inspect the uniform strength.
    /// @return Strength [energy] or no value for a type table.
    [[nodiscard]] std::optional<double> epsilon() const { return scalar(0); }
    /// @brief Inspect the uniform range.
    /// @return Range [length] or no value for a type table.
    [[nodiscard]] std::optional<double> sigma() const { return scalar(1); }
    /// @brief Inspect the supplied rows before mixing.
    /// @return Rows in increasing type order, with (0,0) for uniform parameters.
    [[nodiscard]] const Coeffs& coeffs() const { return coeffs_; }
    /// @brief Inspect the default radius.
    /// @return Input cutoff [length] before overrides.
    [[nodiscard]] double default_cutoff() const { return default_cutoff_; }
    /// @brief Inspect the energy convention.
    /// @return Whether to subtract the cutoff energy.
    [[nodiscard]] bool shift() const { return shift_; }
    /// @brief Inspect the bonded-neighbor weights.
    /// @return Dimensionless 1-2, 1-3 and 1-4 factors.
    [[nodiscard]] std::array<double, 3> special() const { return weights_; }
    /// @brief Identify this pair evaluator.
    /// @return Style name.
    [[nodiscard]] std::string name() const override { return "ufm"; }
    /// @brief Request partner types when using a table.
    /// @return Required stable ghost fields.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
    /// @brief Reset traversal and reserve special-bond storage.
    /// @param ctx Frame and runtime services.
    void build(const BuildContext& ctx) override;

  private:
    struct Entry
    {
        double rc2, inv_sigma2, prefactor, epsilon, offset;
        [[nodiscard]] md::PairTerm radial(double r2, double weight) const;
    };
    [[nodiscard]] std::optional<double> scalar(std::size_t column) const
    {
        if (width_)
            return std::nullopt;
        return coeffs_.begin()->second[column];
    }
    void compute(const LaunchContext& ctx) override;
    Coeffs coeffs_;
    double default_cutoff_;
    bool shift_;
    std::array<double, 3> weights_;
    std::size_t width_{};
    std::vector<Entry> table_;
    internal::SpecialPairRows special_;
    md::PairLoop loop_;
};
} // namespace ATV::cpu
