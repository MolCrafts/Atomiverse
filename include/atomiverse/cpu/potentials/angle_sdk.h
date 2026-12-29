/// @brief SDK harmonic angle with a shifted repulsive endpoint interaction.
#pragma once

#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"

namespace ATV::cpu
{

/// @brief K(θ−θ₀)² plus SPICA repulsion between the two angle endpoints.
/// The endpoint energy belongs to the angle regardless of pair exclusions.
class AngleSDK final : public Potential
{
  public:
    /// @brief Unordered zero-based atom types to (LJ label, ε, σ).
    using Coefficients = std::map<std::pair<int, int>, std::tuple<std::string, double, double>>;

    /// @brief Specify harmonic and repulsive parameters in run units.
    /// @param K Angle stiffnesses [energy/rad²], indexed from zero.
    /// @param theta0 Equilibrium angles [rad].
    /// @param coeffs Complete symmetric triangle of lj9_6, lj12_4, lj12_5 or
    /// lj12_6 entries with ε [energy] and σ [length]. May be empty if disabled.
    /// @param repscale Dimensionless values per angle type (default all ones).
    /// Any positive value enables full repulsion for all types.
    AngleSDK(std::vector<double> K, std::vector<double> theta0, const Coefficients& coeffs,
             const std::vector<double>& repscale = {});
    /// @brief Identify this component.
    /// @return Style name.
    [[nodiscard]] std::string name() const override { return "sdk_angle"; }
    /// @brief Select the bonded profiling group.
    /// @return Bond category.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::bond; }
    /// @brief Assign this term to the angle rRESPA level.
    /// @return Angle term.
    [[nodiscard]] std::optional<ATV::md::RespaTerm> respa_term() const override { return ATV::md::RespaTerm::angle; }
    /// @brief Request endpoint identities when repulsion is active.
    /// @return Stable type field or an empty span.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
    /// @brief Reserve tuple and force storage.
    /// @param ctx Build context.
    void build(const BuildContext& ctx) override;
    /// @brief Accumulate angle energy, forces and virial.
    /// @param ctx Launch context.
    /// @throws std::runtime_error for a zero-length leg with nonzero K or
    /// coincident endpoints with active repulsion.
    void launch(const LaunchContext& ctx) override;
    /// @brief Release tuple storage.
    /// @param ctx Teardown context.
    void destroy(const DestroyContext& ctx) override;

  private:
    enum class Power
    {
        off,
        lj96,
        lj124,
        lj125,
        lj126,
        mixed
    };
    struct Entry
    {
        double minimum2, shift, a, b, na, mb;
        Power power;
    };
    std::vector<double> K_, theta0_;
    std::vector<Entry> table_;
    std::size_t width_ = 0;
    Power power_ = Power::off;
    md::BondedTupleCache cache_;
};
} // namespace ATV::cpu
