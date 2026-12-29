/// @brief Soft-core class-II Lennard-Jones pair evaluator.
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
/// @brief Class-II 9-6 well with soft denominator D = (r/σ)⁶ + α(1−λ)².
class PairLJClass2Soft final : public PairPotential
{
  public:
    /// @brief Type pairs mapped to ε, σ, λ and an optional cutoff.
    using Coeffs = std::map<std::pair<int, int>, std::vector<double>>;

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
    PairLJClass2Soft(const Coeffs& coeffs, double cutoff, double alpha = 0.5, double n = 2, bool shift = false,
                     std::array<double, 3> special = {1, 1, 1});

    /// @brief Inspect the uniform well depth.
    /// @return Full-coupling depth [energy] or no value for typed pairs.
    [[nodiscard]] std::optional<double> epsilon() const { return scalar(0); }
    /// @brief Inspect the uniform minimum distance.
    /// @return Full-coupling distance [length] or no value for typed pairs.
    [[nodiscard]] std::optional<double> sigma() const { return scalar(1); }
    /// @brief Inspect the uniform coupling.
    /// @return Dimensionless coupling or no value for typed pairs.
    [[nodiscard]] std::optional<double> lambda() const { return scalar(2); }
    /// @brief Inspect the input wells before mixing or scaling.
    /// @return Supplied rows keyed by increasing type pair, or (0,0) for a uniform well.
    [[nodiscard]] const Coeffs& coeffs() const { return coeffs_; }
    /// @brief Inspect the default radius before resolving per-pair cutoffs.
    /// @return Constructor cutoff [length].
    [[nodiscard]] double default_cutoff() const { return default_cutoff_; }
    /// @brief Inspect the soft-core term.
    /// @return Dimensionless softness.
    [[nodiscard]] double alpha() const { return alpha_; }
    /// @brief Inspect the coupling exponent.
    /// @return Dimensionless power.
    [[nodiscard]] double n() const { return n_; }
    /// @brief Inspect energy shifting.
    /// @return True if each well is shifted to zero at its cutoff.
    [[nodiscard]] bool shift() const { return shift_; }
    /// @brief Inspect bonded-neighbor scaling.
    /// @return Dimensionless 1-2, 1-3 and 1-4 weights.
    [[nodiscard]] std::array<double, 3> special() const { return weights_; }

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

    [[nodiscard]] std::optional<double> scalar(std::size_t column) const
    {
        if (width_)
            return std::nullopt;
        return coeffs_.begin()->second[column];
    }

    void compute(const LaunchContext& ctx) override;
    Coeffs coeffs_;
    double default_cutoff_, alpha_, n_;
    bool shift_;
    std::size_t width_{};
    std::vector<Entry> table_;
    std::array<double, 3> weights_;
    internal::SpecialPairRows special_;
    md::PairLoop loop_;
};
} // namespace ATV::cpu
