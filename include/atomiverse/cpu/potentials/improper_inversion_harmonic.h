/// @brief Three Wilson–Decius out-of-plane angles about a common centre.
#pragma once

#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/improper.h"
#include <span>
#include <string>
#include <vector>

namespace ATV::cpu
{
/// @brief Harmonic penalty on each unsigned elevation, averaged over the three legs.
/// In (I,J,K,L), I is the centre. Each elevation measures one minimum-image
/// leg above the plane of the other two. The planar force convention is zero.
/// Each improper on row J requires one type and three partner tags (I,K,L).
/// Counts exceeding either row width or the Frame slot limit raise a topology error.
/// Undefined planes and singular gradients raise a geometry error on every
/// rank of a domain-decomposed evaluation, including ranks with no impropers.
class ImproperInversionHarmonic final : public ImproperPotential
{
  public:
    /// @brief Supply nonempty finite tables of equal length indexed by zero-based improper type.
    /// @param K Coefficients including the harmonic prefactor [run energy/rad²].
    /// @param omega0 Equilibrium elevations [rad].
    ImproperInversionHarmonic(std::vector<double> K, std::vector<double> omega0);

    /// @return Per-type input coefficients [run energy/rad²].
    [[nodiscard]] const auto& K() const noexcept { return k_; }
    /// @return Per-type equilibrium elevations [rad].
    [[nodiscard]] const auto& omega0() const noexcept { return omega0_; }
    /// @return Style name.
    [[nodiscard]] std::string name() const override { return "inversion_harmonic_improper"; }
    /// @return Position, tag and reverse-force fields for bonded partners.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override { return base_fields::kEngine; }
    /// @brief Reserve tuples and chunk storage.
    /// @param ctx Build context with the Frame capacity.
    void build(const BuildContext& ctx) override;
    /// @brief Release the Frame binding, retaining local tuple hints for revalidation.
    /// @param ctx Teardown context.
    void destroy(const DestroyContext& ctx) override;

  private:
    void compute(const LaunchContext& ctx) override;
    std::vector<double> k_, omega0_;
    md::BondedTupleCache cache_;
    std::vector<int> tag_rows_;
};
} // namespace ATV::cpu
