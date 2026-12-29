/// @brief Short-range Gaussian wells.
#pragma once

#include <array>
#include <map>
#include <string>
#include <vector>

#include "atomiverse/cpu/potentials/internal/special_pair_rows.h"
#include "atomiverse/cpu/potentials/pair.h"

namespace ATV::cpu
{
/// @brief Zero-centred Gaussian pair energy -A exp(-B r²) inside a strict cutoff.
class PairGauss final : public PairPotential
{
  public:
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
    PairGauss(const std::map<std::pair<int, int>, std::vector<double>>& coeffs, double cutoff,
              const std::string& mix = "geometric", bool shift = false, std::array<double, 3> special = {1, 1, 1});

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
};
} // namespace ATV::cpu
