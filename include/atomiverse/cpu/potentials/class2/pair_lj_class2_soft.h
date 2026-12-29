/// @brief Soft-core class-II Lennard-Jones pair evaluator.
#pragma once

#include <array>
#include <map>
#include <utility>
#include <vector>

#include "atomiverse/cpu/component/pair_evaluator.h"
#include "atomiverse/cpu/potentials/internal/special_pair_rows.h"

namespace ATV::cpu
{
/// @brief Class-II 9-6 well with soft denominator D = (r/σ)⁶ + α(1−λ)².
class PairLJClass2Soft final : public PairPotential
{
  public:
    /// @brief Apply one well to all pairs, independent of atom type.
    /// @param epsilon Full-coupling well depth [energy].
    /// @param sigma Full-coupling minimum distance [length].
    /// @param cutoff Interaction radius [length].
    /// @param alpha Positive dimensionless softness.
    /// @param n Positive dimensionless power of the coupling.
    /// @param lambda Coupling in [0,1].
    /// @param shift Subtract the energy at the cutoff.
    /// @param special Dimensionless 1-2, 1-3 and 1-4 weights in [0,1].
    PairLJClass2Soft(double epsilon, double sigma, double cutoff, double alpha = 0.5, double n = 2, double lambda = 1,
                     bool shift = false, std::array<double, 3> special = {1, 1, 1});

    /// @brief Mix missing cross terms by the sixth-power rule, including their cutoffs.
    /// @param coeffs Unordered type pairs to ε [energy], σ [length], λ in [0,1]
    /// and optional radius [length]. Supply diagonals from type zero and
    /// explicit cross terms between types with different couplings.
    /// @param cutoff Default radius for supplied rows [length].
    /// @param alpha Positive dimensionless softness.
    /// @param n Positive dimensionless power of the coupling.
    /// @param shift Subtract each pair's energy at its cutoff.
    /// @param special Dimensionless 1-2, 1-3 and 1-4 weights in [0,1].
    PairLJClass2Soft(const std::map<std::pair<int, int>, std::vector<double>>& coeffs, double cutoff,
                     double alpha = 0.5, double n = 2, bool shift = false, std::array<double, 3> special = {1, 1, 1});

    /// @brief Identify the evaluator.
    /// @return Pair style name.
    [[nodiscard]] std::string name() const override { return "lj/class2/soft"; }
    /// @brief Request type identities for typed interactions.
    /// @return Stable ghost fields.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
    /// @brief Reserve force and special-bond buffers.
    /// @param ctx Frame and runtime services.
    void build(const BuildContext& ctx) override;

  private:
    struct Entry
    {
        double rc2, strength, inv_sigma6, soft, offset;
        [[nodiscard]] md::PairTerm radial(double q, double weight) const;
    };

    void compute(const LaunchContext& ctx) override;
    std::size_t width_{};
    std::vector<Entry> table_;
    std::array<double, 3> weights_;
    internal::SpecialPairRows special_;
    md::PairLoop loop_;
};
} // namespace ATV::cpu
