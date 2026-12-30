/// @file cpu/potentials/rebo.h
/// @brief Second-generation reactive empirical bond order for hydrocarbons.
#pragma once

#include <array>
#include <vector>

#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"

namespace ATV::cpu
{
/// @brief Fixed second-generation C/H potential in metal units, including
/// conjugation and the internal C–C dihedral. Supply atomic numbers and tags.
class REBO : public Potential, public NeighborConsumer
{
  public:
    /// @brief Maximum bond distance.
    /// @return Neighbor cutoff in angstrom, excluding skin.
    [[nodiscard]] AccReal neighbor_cutoff() const override { return 2.0; }
    /// @brief Three successive bonds can contribute to a force.
    /// @return Communication range in angstrom, excluding skin.
    [[nodiscard]] AccReal halo_cutoff() const override { return 3 * neighbor_cutoff(); }
    [[nodiscard]] std::string name() const override { return "rebo"; }
    [[nodiscard]] NeighborListMode neighbor_list_mode() const override { return NeighborListMode::Full; }
    [[nodiscard]] bool requires_ghost_neighbor_rows() const override { return true; }
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override
    {
        static constexpr std::array fields = {GhostField::read_stable(kAtom_tag, "REBO"),
                                              GhostField::read_stable(kAtom_atomic_number, "REBO")};
        return fields;
    }
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

  private:
    std::vector<std::array<double, 2>> coordination_;
};
} // namespace ATV::cpu
