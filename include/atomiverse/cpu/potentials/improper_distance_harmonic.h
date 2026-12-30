#pragma once

#include <string>
#include <vector>

#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/improper.h"

namespace ATV::cpu
{

/// @brief Harmonic energy K (q − target)² for ordered I,J,K,L tuples stored on J.
/// The signed height d of I above JKL uses the unit normal along JK × KL.
/// Each displacement uses its own minimum image. A degenerate plane is undefined.
class ImproperDistanceHarmonic final : public Improper
{
  public:
    /// @brief Choose q = d or q = d².
    enum class Coordinate
    {
        distance,
        squared_distance
    };

    /// @brief Construct with finite tables indexed by zero-based improper type.
    /// @param K Force constants including any prefactor [energy/length² or energy/length⁴].
    /// @param target Equilibrium q [length or length² in run units].
    /// @param coordinate Coordinate used for every type.
    ImproperDistanceHarmonic(std::vector<double> K, std::vector<double> target,
                             Coordinate coordinate = Coordinate::distance);

    /// @brief Read the force constants.
    /// @return Per-type K in energy per squared coordinate.
    [[nodiscard]] const std::vector<double>& K() const { return K_; }
    /// @brief Read the targets.
    /// @return Per-type reference values in coordinate units.
    [[nodiscard]] const std::vector<double>& target() const { return target_; }
    /// @brief Identify the harmonic coordinate.
    /// @return The selected distance convention.
    [[nodiscard]] Coordinate coordinate() const { return coordinate_; }

    /// @brief Declare the positions and force tallies of remote partners.
    /// @return Per-step position reads and force reductions to the owner.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override
    {
        static constexpr GhostField fields[]{GhostField::read_each_step(kAtom_x, "ImproperDistanceHarmonic"),
                                             GhostField::read_each_step(kAtom_y, "ImproperDistanceHarmonic"),
                                             GhostField::read_each_step(kAtom_z, "ImproperDistanceHarmonic"),
                                             GhostField::reduce_to_owner(kAtom_fx, "ImproperDistanceHarmonic"),
                                             GhostField::reduce_to_owner(kAtom_fy, "ImproperDistanceHarmonic"),
                                             GhostField::reduce_to_owner(kAtom_fz, "ImproperDistanceHarmonic")};
        return fields;
    }

    /// @brief Identify this evaluator.
    /// @return The distance improper style name.
    [[nodiscard]] std::string name() const override { return "distance_harmonic_improper"; }

    /// @brief Reserve tuple and force storage.
    /// @param ctx Frame and runtime at setup.
    void build(const BuildContext& ctx) override;
    /// @brief Release the resolved topology.
    /// @param ctx Frame and runtime at teardown.
    void destroy(const DestroyContext& ctx) override;

  private:
    void compute(const LaunchContext& ctx) override;

    std::vector<double> K_, target_;
    Coordinate coordinate_;
    md::BondedTupleCache cache_;
};

} // namespace ATV::cpu
