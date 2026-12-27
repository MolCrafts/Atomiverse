#pragma once
#include "atomiverse/cpu/potentials/bond.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include <array>
#include <optional>
#include <vector>

namespace ATV::cpu {
/// @brief Independently spline-resampled energy and signed force with linear lookup.
class BondTable final : public Bond {
  public:
    /// @brief Supply one table per raw zero-based bond type.
    /// @param radii Strictly increasing nonnegative knots [length].
    /// @param energies Energy samples [energy].
    /// @param forces Outward radial forces [energy/length].
    /// @param points Uniform lookup grid size (at least three).
    /// @param fp Optional endpoint force derivatives per type [energy/length²].
    /// Missing pairs use endpoint secants.
    BondTable(const std::vector<std::vector<double>>& radii,
              const std::vector<std::vector<double>>& energies,
              const std::vector<std::vector<double>>& forces, int points,
              const std::vector<std::optional<std::array<double, 2>>>& fp = {});
    /// @brief Identify the style.
    /// @return Profiling label.
    std::string name() const override { return "table_bond"; }
    /// @brief Reserve topology and force storage.
    /// @param ctx Setup context.
    void build(const BuildContext& ctx) override;
    /// @brief Release cached topology.
    /// @param ctx Teardown context.
    void destroy(const DestroyContext& ctx) override;

  private:
    void compute(const LaunchContext& ctx) override;
    struct Entry {
        double energy, force, de, df;
    };
    struct Grid {
        double lo, step, inverse;
        std::vector<Entry> entries;
    };
    std::vector<Grid> grids_;
    md::BondedTupleCache cache_;
};
} // namespace ATV::cpu
