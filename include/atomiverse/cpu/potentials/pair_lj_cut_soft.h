#pragma once

#include <array>
#include <map>
#include <utility>
#include <vector>

#include "atomiverse/cpu/component/pair_evaluator.h"
#include "atomiverse/cpu/potentials/internal/special_pair_rows.h"

namespace ATV::cpu
{
/// @brief Soft-core Lennard-Jones with an independent coupling per unordered type pair.
class PairLJCutSoft final : public PairPotential
{
  public:
    /// @brief Construct a complete, immutable table in run units.
    /// @param coeffs Zero-based pairs mapped to epsilon [energy], sigma [length],
    /// lambda in [0,1] and an optional cutoff [length]. Include every cross pair.
    /// @param cutoff Default interaction radius [length].
    /// @param alpha Positive dimensionless strength of the quadratic softening.
    /// @param n Dimensionless amplitude exponent, at least one.
    /// @param shift Subtract the coupled energy at each pair's own cutoff.
    /// @param special Weights in [0,1] for 1-2, 1-3 and 1-4 neighbors.
    PairLJCutSoft(const std::map<std::pair<int, int>, std::vector<double>>& coeffs, double cutoff, double alpha = 0.5,
                  double n = 1, bool shift = false, std::array<double, 3> special = {1, 1, 1});

    /// @brief Identify the interaction.
    /// @return Pair style name.
    [[nodiscard]] std::string name() const override { return "lj/cut/soft"; }

    /// @brief Read the coupling of an unordered type pair.
    /// @param i First zero-based type.
    /// @param j Second zero-based type.
    /// @return Dimensionless lambda.
    [[nodiscard]] double coupling(int i, int j) const;

    /// @brief Read the partial derivative at fixed geometry and fixed other couplings.
    /// @param i First zero-based type.
    /// @param j Second zero-based type.
    /// @return Partial from the last successful evaluation [run energy].
    /// @throws std::logic_error if no result is available.
    [[nodiscard]] double dU_dlambda(int i, int j) const;

    /// @brief Declare stable type indices for image partners.
    /// @return Ghost fields read by this interaction.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;

    /// @brief Reserve neighbor and derivative scratch.
    /// @param ctx Frame and execution resources.
    void build(const BuildContext& ctx) override;

  private:
    struct Entry
    {
        double rc2, inverse_sigma6, offset, amplitude, derivative, slope, gc, hc, lambda;
        std::size_t bin;
    };

    [[nodiscard]] const Entry& entry(int i, int j) const;
    void compute(const LaunchContext& ctx) override;

    std::array<double, 3> weights_;
    std::size_t width_ = 0;
    std::vector<Entry> table_;
    std::vector<double> partials_, scratch_;
    std::size_t stride_ = 0;
    bool available_ = false;
    md::PairLoop loop_;
    internal::SpecialPairRows special_;
};
} // namespace ATV::cpu
