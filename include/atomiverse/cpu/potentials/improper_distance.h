/// @brief Quadratic and quartic restraint on an atom's distance to a plane.
#pragma once

#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/improper.h"
#include <vector>

namespace ATV::cpu
{
/// @brief For each (A,B,C,D), add K2 d² + K4 d⁴ for A's distance d to plane BCD.
/// B, C and D must span a finite plane after minimum imaging relative to B.
/// In a spatially decomposed run, an invalid plane or nonfinite energy on
/// any rank raises std::runtime_error on every rank before energy and virial are added.
class ImproperDistance final : public Improper
{
  public:
    /// @brief Supply nonempty finite tables of equal length indexed by raw improper type.
    /// @param K2 Quadratic coefficients [run energy/length²], including any prefactor.
    /// @param K4 Quartic coefficients [run energy/length⁴], including any prefactor.
    ImproperDistance(std::vector<double> K2, std::vector<double> K4);

    /// @brief Read the quadratic table.
    /// @return Coefficients [run energy/length²] in type order.
    [[nodiscard]] const std::vector<double>& K2() const { return K2_; }
    /// @brief Read the quartic table.
    /// @return Coefficients [run energy/length⁴] in type order.
    [[nodiscard]] const std::vector<double>& K4() const { return K4_; }

    /// @brief Identify the component.
    /// @return Distance improper style name.
    [[nodiscard]] std::string name() const override { return "distance_improper"; }
    /// @brief Read partner positions by tag and return forces to owners.
    /// @return Standard position, tag and force fields.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override { return base_fields::kEngine; }

    /// @brief Reserve tuple and force buffers.
    /// @param ctx Build context.
    void build(const BuildContext& ctx) override;
    /// @brief Release cached tuples.
    /// @param ctx Teardown context.
    void destroy(const DestroyContext& ctx) override;

  private:
    void resolve(const LaunchContext& ctx);
    void compute(const LaunchContext& ctx) override;
    std::vector<double> K2_, K4_;
    md::BondedTupleCache cache_;
};
} // namespace ATV::cpu
