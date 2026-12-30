/// @brief Coarse-grained nanotube bending with optional buckling.
#pragma once
#include "atomiverse/cpu/potentials/angle.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include <span>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

namespace ATV::cpu
{
/// @brief Harmonic energy about a straight tube, optionally linear from the critical bend onward.
/// The buckled moment applies at equality. The force denominator uses a sine floor of 0.001.
class AngleNanotubeBend final : public AnglePotential
{
  public:
    /// @brief Carbon moment law beyond the critical bend.
    enum class Mode
    {
        harmonic,
        buckling
    };
    /// @brief Carbon (n,m,L,mode), harmonic H, or buckling (H,B,beta).
    using Row = std::variant<std::tuple<int, int, double, Mode>, double, std::tuple<double, double, double>>;

    /// @brief Set the complete table indexed by zero-based angle type.
    /// @param rows L in physical run lengths, H in energy/rad², B in energy/rad, beta in (0,pi] radians.
    explicit AngleNanotubeBend(std::vector<Row> rows);
    /// @return Original rows before conversion to the run units.
    [[nodiscard]] const auto& rows() const noexcept { return rows_; }
    /// @return Component identifier.
    [[nodiscard]] std::string name() const override { return "nanotube_bend"; }
    /// @return Ghost positions, tags and forces for the angle loop.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override { return base_fields::kEngine; }
    /// @brief Prepare the per-type moment law and reserve storage.
    /// @param ctx Build context with run units.
    void build(const BuildContext& ctx) override;
    /// @brief Invalidate resolved angle tuples.
    /// @param ctx Teardown context.
    void destroy(const DestroyContext& ctx) override;

  private:
    void compute(const LaunchContext& ctx) override;
    struct Coefficients
    {
        double h, moment, beta, offset;
    };
    std::vector<Row> rows_;
    std::vector<Coefficients> coefficients_;
    md::BondedTupleCache cache_;
};
} // namespace ATV::cpu
