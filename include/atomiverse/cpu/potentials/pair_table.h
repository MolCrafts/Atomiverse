/// @brief Linear pair tables on squared-distance grids.
#pragma once

#include <array>
#include <map>
#include <optional>
#include <tuple>
#include <vector>

#include "atomiverse/cpu/potentials/internal/special_pair_rows.h"
#include "atomiverse/cpu/potentials/pair.h"

namespace ATV::cpu {
/// @brief Independent energy and radial force samples in run units.
class PairTable final : public PairPotential {
  public:
    /// @brief Radii, energies, radial forces, cutoff, endpoint force slopes
    /// and RSQ flag, with the same units as the uniform constructor.
    using Samples = std::tuple<std::vector<double>, std::vector<double>,
                               std::vector<double>, std::optional<double>,
                               std::optional<std::array<double, 2>>, bool>;

    /// @brief Apply one table to all atoms.
    /// @param radii Increasing positive radii [length].
    /// @param energy Independent energies [energy].
    /// @param force Radial forces [energy/length], positive for repulsion.
    /// @param length Internal squared-distance node count (at least two).
    /// @param cutoff Exclusive outer radius [length], defaults to final radius.
    /// @param fprime Endpoint force slopes [energy/length²], defaults to secants.
    /// @param rsq Regenerate radii uniformly in r² between the endpoints.
    /// @param special Dimensionless 1-2, 1-3 and 1-4 weights in [0,1].
    PairTable(std::vector<double> radii, std::vector<double> energy,
              std::vector<double> force, int length,
              std::optional<double> cutoff = {},
              std::optional<std::array<double, 2>> fprime = {},
              bool rsq = false, std::array<double, 3> special = {1, 1, 1});

    /// @brief Set every unordered type pair explicitly, without mixing.
    /// @param coeffs Zero-based type pairs mapped to samples in run units.
    /// @param length Internal node count per table.
    /// @param special Dimensionless 1-2, 1-3 and 1-4 weights in [0,1].
    PairTable(const std::map<std::pair<int, int>, Samples>& coeffs, int length,
              std::array<double, 3> special = {1, 1, 1});
    /// @brief Identify this evaluator.
    /// @return Pair style name.
    std::string name() const override { return "table"; }
    /// @brief Request stable types for typed tables.
    /// @return Required ghost fields.
    std::span<const GhostField> declare_ghosts() const override;
    /// @brief Prepare neighbor and special-bond storage.
    /// @param ctx Frame and runtime services.
    void build(const BuildContext& ctx) override;

  private:
    struct Interval {
        double energy, de, g, dg;
    };
    struct Grid {
        double inner, outer, step, inverse;
        std::size_t offset;
    };
    Grid append(const Samples& samples, int length);
    void compute(const LaunchContext& ctx) override;
    std::vector<Grid> grids_;
    std::vector<Interval> intervals_;
    std::size_t width_ = 0;
    int bins_;
    bool common_grid_ = true;
    std::array<double, 3> weights_;
    internal::SpecialPairRows special_;
    md::PairLoop loop_;
};
} // namespace ATV::cpu
