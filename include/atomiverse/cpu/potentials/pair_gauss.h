/// @brief Short-range Gaussian wells.
#pragma once

#include <array>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/cpu/component/pair_evaluator.h"
#include "atomiverse/cpu/potentials/internal/special_pair_rows.h"

namespace ATV::cpu
{
/// @brief Zero-centred Gaussian pair energy -A exp(-B r²) inside a strict cutoff.
class PairGauss final : public PairPotential
{
  public:
    /// @brief Type pairs mapped to A, B and an optional cutoff.
    using Coeffs = std::map<std::pair<int, int>, std::vector<double>>;

    /// @brief Apply the same well to every pair, independent of atom type.
    /// @param amplitude Signed A [energy], positive for attraction.
    /// @param B Positive decay coefficient [length⁻²].
    /// @param cutoff Interaction radius [length].
    /// @param shift Subtract the energy at the cutoff.
    /// @param special Dimensionless 1-2, 1-3 and 1-4 weights in [0,1].
    PairGauss(double amplitude, double B, double cutoff, bool shift = false, std::array<double, 3> special = {1, 1, 1});

    /// @brief Resolve a symmetric table, mixing only missing cross terms.
    /// @param coeffs Zero-based type pairs to A [energy], B [length⁻²] and
    /// optional cutoff [length]. Supply a diagonal for every type.
    /// @param cutoff Default interaction radius [length].
    /// @param mix Width and radius rule, geometric, arithmetic or sixthpower.
    /// @param shift Subtract each pair's energy at its own cutoff.
    /// @param special Dimensionless 1-2, 1-3 and 1-4 weights in [0,1].
    PairGauss(const Coeffs& coeffs, double cutoff, const std::string& mix = "geometric", bool shift = false,
              std::array<double, 3> special = {1, 1, 1});

    /// @brief Inspect the uniform amplitude.
    /// @return Signed A [energy] or no value for typed wells.
    [[nodiscard]] std::optional<double> amplitude() const
    {
        return width_ ? std::nullopt : std::optional{entries_.front().amplitude};
    }
    /// @brief Inspect the uniform decay coefficient.
    /// @return B [length⁻²] or no value for typed wells.
    [[nodiscard]] std::optional<double> B() const
    {
        return width_ ? std::nullopt : std::optional{entries_.front().decay};
    }
    /// @brief Inspect the supplied wells before mixing.
    /// @return Input rows keyed by increasing type pair, or (0,0) for a uniform well.
    [[nodiscard]] const Coeffs& coeffs() const { return coeffs_; }
    /// @brief Inspect the radius before per-pair overrides.
    /// @return Constructor cutoff [length].
    [[nodiscard]] double default_cutoff() const { return default_cutoff_; }
    /// @brief Inspect the width and radius mixing rule.
    /// @return Rule name, geometric by default.
    [[nodiscard]] const std::string& mix() const { return mix_; }
    /// @brief Inspect the energy shift.
    /// @return True if each well is shifted to zero at its cutoff.
    [[nodiscard]] bool shift() const { return shift_; }
    /// @brief Inspect bonded-neighbor scaling.
    /// @return Dimensionless 1-2, 1-3 and 1-4 weights.
    [[nodiscard]] std::array<double, 3> special() const { return weights_; }

    /// @brief Identify the pair law.
    /// @return Style name.
    [[nodiscard]] std::string name() const override { return "gauss"; }
    /// @brief Request partner types for a typed table.
    /// @return Stable ghost fields.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
    /// @brief Reserve force and special-bond storage.
    /// @param ctx Frame and runtime services.
    void build(const BuildContext& ctx) override;

  private:
    struct Entry
    {
        double rc2, decay, amplitude, force, offset;
    };
    void compute(const LaunchContext& ctx) override;
    std::size_t width_ = 0;
    std::vector<Entry> entries_;
    std::array<double, 3> weights_;
    internal::SpecialPairRows special_;
    md::PairLoop loop_;
    Coeffs coeffs_;
    double default_cutoff_;
    std::string mix_;
    bool shift_;
};
} // namespace ATV::cpu
