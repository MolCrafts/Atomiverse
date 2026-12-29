/// @brief Lennard-Jones potential with a cubic continuation.
#pragma once

#include <array>
#include <optional>
#include <vector>

#include "atomiverse/core/lj_type_coeff.h"
#include "atomiverse/cpu/component/pair_evaluator.h"
#include "atomiverse/cpu/potentials/internal/special_pair_rows.h"

namespace ATV::cpu
{

/// @brief Holian–Ravelo 12–6 well joined at its inflection point to a cubic
/// with zero energy and slope at 67/48 times the join radius.
class PairLJCubic final : public PairPotential
{
  public:
    /// @brief Use a single well for every pair, independent of atom type.
    /// @param epsilon Nonnegative well depth [energy].
    /// @param sigma Positive zero crossing [length].
    /// @param special Dimensionless 1–2, 1–3 and 1–4 weights in [0,1].
    PairLJCubic(double epsilon, double sigma, std::array<double, 3> special = {1, 1, 1});

    /// @brief Mix missing cross terms geometrically, with symmetric explicit overrides.
    /// @param coeffs Diagonal and optional cross rows in run units (energy, length).
    /// Leave row cutoffs unset. Type IDs are consecutive from zero or one.
    /// @param special Dimensionless 1–2, 1–3 and 1–4 weights in [0,1].
    explicit PairLJCubic(std::vector<LJTypeCoeff> coeffs, std::array<double, 3> special = {1, 1, 1});

    /// @brief Inspect the uniform well depth.
    /// @return Depth [energy] or no value for typed pairs.
    [[nodiscard]] std::optional<double> epsilon() const
    {
        return width_ ? std::nullopt : std::optional{coeffs_.front().epsilon};
    }
    /// @brief Inspect the uniform zero crossing.
    /// @return Distance [length] or no value for typed pairs.
    [[nodiscard]] std::optional<double> sigma() const
    {
        return width_ ? std::nullopt : std::optional{coeffs_.front().sigma};
    }
    /// @brief Inspect the input wells before mixing and cutoff derivation.
    /// @return Rows in input order, or one (0, 0) row for a uniform well.
    [[nodiscard]] const std::vector<LJTypeCoeff>& coeffs() const { return coeffs_; }
    /// @brief Inspect bonded-neighbor scaling.
    /// @return Dimensionless 1–2, 1–3 and 1–4 weights.
    [[nodiscard]] std::array<double, 3> special() const { return weights_; }

    /// @brief Identify this pair interaction.
    /// @return Style name.
    [[nodiscard]] std::string name() const override { return "lj/cubic"; }

    /// @brief Request stable type IDs for typed coefficients.
    /// @return Required ghost fields.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;

    /// @brief Reserve pair and special-bond storage.
    /// @param ctx Frame and runtime services.
    void build(const BuildContext& ctx) override;

  private:
    struct Entry
    {
        double epsilon, sigma2, join2, cutoff2, cutoff, inv_width, energy_scale, force_scale;
    };
    void compute(const LaunchContext& ctx) override;

    std::vector<Entry> table_;
    std::size_t width_ = 0;
    std::array<double, 3> weights_;
    internal::SpecialPairRows special_;
    md::PairLoop loop_;
    std::vector<LJTypeCoeff> coeffs_;
};
} // namespace ATV::cpu
