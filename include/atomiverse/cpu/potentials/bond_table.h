#pragma once
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include <array>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ATV::cpu
{
/// @brief Independently spline-resampled energy and signed force with linear or cubic lookup.
class BondTable final : public Potential
{
  public:
    /// @brief Supply one table per raw zero-based bond type.
    /// @param radii Strictly increasing nonnegative knots [length].
    /// @param energies Energy samples [energy].
    /// @param forces Outward radial forces [energy/length].
    /// @param points Uniform lookup grid size (at least three).
    /// @param fp Optional endpoint force derivatives per type [energy/length²].
    /// Missing pairs use endpoint secants.
    /// @param interpolation "linear" (default) or "spline" for independent lookup in distance.
    BondTable(const std::vector<std::vector<double>>& radii, const std::vector<std::vector<double>>& energies,
              const std::vector<std::vector<double>>& forces, int points,
              const std::vector<std::optional<std::array<double, 2>>>& fp = {},
              const std::string& interpolation = "linear");
    /// @brief Identify the uniform-grid interpolation rule.
    /// @return "linear" or "spline".
    [[nodiscard]] std::string_view interpolation() const { return spline_ ? "spline" : "linear"; }
    /// @brief Identify the style.
    /// @return Profiling label.
    [[nodiscard]] std::string name() const override { return "table_bond"; }
    /// @brief Account for this term in the bond energy.
    /// @return The bond profiling category.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::bond; }

    /// @brief Schedule this term at the bonded rRESPA level.
    /// @return The bond term.
    [[nodiscard]] std::optional<ATV::md::RespaTerm> respa_term() const override { return ATV::md::RespaTerm::bond; }

    /// @brief The energy depends only on bond geometry for fixed coefficients.
    /// @return True for trial evaluations.
    [[nodiscard]] bool trial_invariant() const override { return true; }

    /// @brief Reserve topology and force storage.
    /// @param ctx Setup context.
    void build(const BuildContext& ctx) override;
    /// @brief Accumulate tabulated bond energy, forces and virial.
    /// @param ctx Driver evaluation context.
    void launch(const LaunchContext& ctx) override;
    /// @brief Release cached topology.
    /// @param ctx Teardown context.
    void destroy(const DestroyContext& ctx) override;

  private:
    template <std::size_t N>
    struct alignas(2 * N * sizeof(double)) Interval
    {
        std::array<double, N> energy, force;
    };
    struct Grid
    {
        double lo, step, inverse, lower_limit, upper_limit;
        std::vector<Interval<2>> linear;
        std::vector<Interval<4>> cubic;
    };
    void append(const std::vector<double>& x, const std::vector<double>& e, const std::vector<double>& f, int points,
                std::optional<std::array<double, 2>> ends);
    bool spline_;
    std::vector<Grid> grids_;
    md::BondedTupleCache cache_;
};
} // namespace ATV::cpu
