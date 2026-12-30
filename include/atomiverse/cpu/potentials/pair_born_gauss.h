/// @brief Born–Mayer repulsion and a Gaussian well.
#pragma once

#include <array>
#include <map>
#include <variant>
#include <vector>

#include "atomiverse/cpu/component/pair_evaluator.h"
#include "atomiverse/cpu/potentials/internal/special_pair_rows.h"

namespace ATV::cpu
{
/// @brief Bomont–Bretonnet potential A₀ exp(−αr) − A₁ exp(−β(r−r₀)²) inside a common cutoff.
class PairBornGauss final : public PairPotential
{
  public:
    /// @brief One (A₀, α, A₁, β, r₀) row in run units.
    using Coefficients = std::array<double, 5>;
    /// @brief Coefficients indexed by unordered force-field type pairs.
    using TypePairs = std::map<std::pair<int, int>, Coefficients>;

    /// @brief Use the same coefficients for all atoms.
    /// @param a0 Born amplitude [energy].
    /// @param alpha Positive Born decay [inverse length].
    /// @param a1 Gaussian amplitude [energy].
    /// @param beta Positive Gaussian decay [inverse length squared].
    /// @param r0 Gaussian centre [length].
    /// @param cutoff Interaction radius [length].
    /// @param energy_shift Subtract the energy at the cutoff.
    /// @param special Weights in [0, 1] for bonded shells 1–2, 1–3 and 1–4.
    PairBornGauss(double a0, double alpha, double a1, double beta, double r0, double cutoff, bool energy_shift = false,
                  std::array<double, 3> special = {1, 1, 1});

    /// @brief Use explicit pair coefficients without mixing.
    /// @param coeffs Every unordered zero-based pair mapped to (A₀, α, A₁, β, r₀) in the units above.
    /// @param cutoff Common interaction radius [length].
    /// @param energy_shift Subtract each pair's energy at the cutoff.
    /// @param special Weights in [0, 1] for bonded shells 1–2, 1–3 and 1–4.
    PairBornGauss(const TypePairs& coeffs, double cutoff, bool energy_shift = false,
                  std::array<double, 3> special = {1, 1, 1});

    /// @brief Inspect the configured coefficients in run units.
    /// @return A uniform row or a snapshot of the type pairs with keys (i, j) where i ≤ j.
    [[nodiscard]] std::variant<Coefficients, TypePairs> coeffs() const;
    /// @brief Inspect the energy shift setting.
    /// @return True if shifting was requested, even when the cutoff energy vanishes.
    [[nodiscard]] bool energy_shift() const { return energy_shift_; }
    /// @brief Inspect the bonded-shell weights.
    /// @return Dimensionless 1–2, 1–3 and 1–4 weights, in that order.
    [[nodiscard]] std::array<double, 3> special() const { return weights_; }

    /// @brief Identify the pair style.
    /// @return Style name.
    [[nodiscard]] std::string name() const override { return "born/gauss"; }
    /// @brief Request type IDs for partners in typed runs.
    /// @return Stable ghost fields.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
    /// @brief Reserve traversal and bonded-shell storage.
    /// @param ctx Frame and runtime services.
    void build(const BuildContext& ctx) override;

  private:
    void compute(const LaunchContext& ctx) override;
    struct Entry
    {
        double a0, alpha, a1, beta, r0, offset;
    };
    std::vector<Entry> table_;
    std::size_t width_ = 0;
    std::array<double, 3> weights_;
    internal::SpecialPairRows special_;
    md::PairLoop loop_;
    bool energy_shift_;
};
} // namespace ATV::cpu
