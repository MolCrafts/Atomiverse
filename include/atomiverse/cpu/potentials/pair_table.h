/// @brief Linear or clamped cubic pair tables on squared-distance grids.
#pragma once

#include <array>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/potentials/internal/special_pair_rows.h"

namespace ATV::cpu
{
/// @brief Independent energy and radial force samples in run units.
class PairTable final : public Potential, public NeighborConsumer
{
  public:
    /// @brief Radii, energies, radial forces, cutoff, endpoint force slopes
    /// and RSQ flag, with the same units as the uniform constructor.
    using Samples = std::tuple<std::vector<double>, std::vector<double>, std::vector<double>, std::optional<double>,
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
    /// @param interpolation "linear" (default) or "spline" for independent E and F/r lookup in r².
    PairTable(std::vector<double> radii, std::vector<double> energy, std::vector<double> force, int length,
              std::optional<double> cutoff = {}, std::optional<std::array<double, 2>> fprime = {}, bool rsq = false,
              std::array<double, 3> special = {1, 1, 1}, const std::string& interpolation = "linear");

    /// @brief Set every unordered type pair explicitly, without mixing.
    /// @param coeffs Zero-based type pairs mapped to samples in run units.
    /// @param length Internal node count per table.
    /// @param special Dimensionless 1-2, 1-3 and 1-4 weights in [0,1].
    /// @param interpolation "linear" (default) or "spline" for independent E and F/r lookup in r².
    PairTable(const std::map<std::pair<int, int>, Samples>& coeffs, int length,
              std::array<double, 3> special = {1, 1, 1}, const std::string& interpolation = "linear");
    /// @brief Identify this evaluator.
    /// @return Pair style name.
    [[nodiscard]] std::string name() const override { return "table"; }
    /// @brief Report the lookup mode on the squared-distance grid.
    /// @return "linear" or "spline".
    [[nodiscard]] std::string_view interpolation() const { return spline_ ? "spline" : "linear"; }

    /// @brief Largest interaction radius across all tables.
    /// @return Exclusive cutoff [length].
    [[nodiscard]] AccReal pair_cutoff() const { return cutoff_; }

    /// @brief Declare the required pair list coverage.
    /// @return Maximum interaction radius [length].
    [[nodiscard]] AccReal neighbor_cutoff() const override { return cutoff_; }

    /// @brief Expose this consumer to the neighbor provider.
    /// @return This object's neighbor contract.
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }

    /// @brief Assign this interaction to the pair level of rRESPA.
    /// @return Pair force term.
    [[nodiscard]] std::optional<ATV::md::RespaTerm> respa_term() const override { return ATV::md::RespaTerm::pair; }

    /// @brief Request stable types for typed tables.
    /// @return Required ghost fields.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
    /// @brief Prepare neighbor and special-bond storage.
    /// @param ctx Frame and runtime services.
    void build(const BuildContext& ctx) override;

    /// @brief Accumulate table energies, forces and physical virials.
    /// @param ctx Current frame and neighbor list.
    void launch(const LaunchContext& ctx) override;

  private:
    template <std::size_t N>
    struct Interval
    {
        std::array<double, N> g, energy;
    };
    struct Grid
    {
        double inner, outer, step, inverse;
        std::size_t offset;
    };
    Grid append(const Samples& samples);
    AccReal cutoff_ = 0;
    std::vector<Grid> grids_;
    std::vector<Interval<2>> intervals_;
    std::vector<Interval<4>> cubics_;
    bool spline_;
    std::size_t width_ = 0;
    int bins_;
    bool common_grid_ = true;
    std::array<double, 3> weights_;
    internal::SpecialPairRows special_;
    md::PairLoop loop_;
};
} // namespace ATV::cpu
