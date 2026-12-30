/// @file cpu/potentials/uf3.h
/// @brief Two- and three-body cubic spline potential in metal units.
#pragma once

#include <array>
#include <map>
#include <memory>
#include <string>

#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"

namespace ATV::cpu
{
/// @brief UF3 directed pairs and unordered neighbour pairs at each centre.
class UF3 : public Potential, public NeighborConsumer
{
  public:
    /// @brief Read the unified cubic B-spline tables once.
    /// @param text Unified UF3 parameter text (eV, angstrom).
    /// @param mapping Frame atomic numbers to distinct element labels.
    /// @param threebody Include all three-body terms in addition to the pairs.
    UF3(const std::string& text, const std::map<int, std::string>& mapping, bool threebody = true);

    /// @brief Range for the full neighbour list.
    /// @return Largest pair cutoff in angstrom, excluding skin.
    [[nodiscard]] AccReal neighbor_cutoff() const override;
    [[nodiscard]] std::string name() const override { return "uf3"; }
    [[nodiscard]] NeighborListMode neighbor_list_mode() const override { return NeighborListMode::Full; }
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override
    {
        static constexpr std::array fields = {GhostField::read_stable(kAtom_atomic_number, "UF3")};
        return fields;
    }
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

  private:
    struct Model;
    std::shared_ptr<const Model> model_;
    template <bool Forces, bool Stress>
    void evaluate(const LaunchContext& ctx) const;
};
} // namespace ATV::cpu
