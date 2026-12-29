#pragma once
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include <array>
#include <optional>
#include <string>
#include <vector>

namespace ATV::cpu
{
/// @brief Independently tabulated bending energy and signed angular force.
class AngleTable final : public Potential
{
  public:
    /// @brief Resample one table per zero-based angle type with clamped splines.
    /// @param angles_deg Increasing knots from 0 to 180 degrees inclusive.
    /// @param energies Energy samples in run energy units.
    /// @param forces_per_degree Signed angular forces [energy/degree].
    /// @param points Uniform grid size including both endpoints (at least two).
    /// @param interpolation Lookup mode, "linear" or "spline".
    /// @param fp Optional force slopes at 0 and 180 [energy/degree²] per type.
    /// Missing pairs use the end secants.
    AngleTable(const std::vector<std::vector<double>>& angles_deg, const std::vector<std::vector<double>>& energies,
               const std::vector<std::vector<double>>& forces_per_degree, int points,
               const std::string& interpolation = "linear",
               const std::vector<std::optional<std::array<double, 2>>>& fp = {});
    /// @brief Identify the style.
    /// @return Profiling label.
    [[nodiscard]] std::string name() const override { return "table_angle"; }
    /// @brief Reserve topology and force storage.
    /// @param ctx Build context.
    void build(const BuildContext& ctx) override;
    /// @brief Release resolved rows.
    /// @param ctx Teardown context.
    void destroy(const DestroyContext& ctx) override;

    /// @brief Accumulate bending energy and requested forces and virial.
    /// @param ctx Launch context.
    void launch(const LaunchContext& ctx) override;
    /// @brief Account for this interaction as bonded work.
    /// @return Bond profiling category.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::bond; }
    /// @brief Schedule the force on the angle rRESPA level.
    /// @return Angle term.
    [[nodiscard]] std::optional<ATV::md::RespaTerm> respa_term() const override { return ATV::md::RespaTerm::angle; }
    /// @brief The tables depend only on angle geometry.
    /// @return True for every trial.
    [[nodiscard]] bool trial_invariant() const override { return true; }

  private:
    struct alignas(64) Interval
    {
        std::array<double, 4> energy, force;
    };
    std::vector<Interval> intervals_;
    std::vector<double> knots_;
    double step_;
    bool spline_;
    md::BondedTupleCache cache_;
};
} // namespace ATV::cpu
