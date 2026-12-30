/// @file cpu/potentials/adp.h
/// @brief Tabulated angular-dependent potential for alloys.
#pragma once

#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/potentials/internal/setfl.h"

namespace ATV::cpu
{
/// @brief Apostol and Mishin angular-dependent potential in metal units.
/// Requires atomic numbers and a full neighbor list covering the file cutoff.
class ADP : public Potential, public NeighborConsumer
{
  public:
    /// @brief Read embedding, density, radial pair, dipole and quadrupole functions.
    /// @param text Complete ADP file contents (eV and angstrom).
    /// @param mapping Frame atomic numbers to distinct file labels.
    ADP(const std::string& text, const std::map<int, std::string>& mapping);
    /// @brief Determine the interaction range.
    /// @return Cutoff in angstrom, excluding skin.
    [[nodiscard]] AccReal neighbor_cutoff() const override { return tables_.cutoff(); }
    [[nodiscard]] std::string name() const override { return "adp"; }
    [[nodiscard]] NeighborListMode neighbor_list_mode() const override { return NeighborListMode::Full; }
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override
    {
        static constexpr std::array fields = {GhostField::read_stable(kAtom_atomic_number, "ADP")};
        return fields;
    }
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

  private:
    ADP(std::istringstream stream, const std::map<int, std::string>& mapping);
    template <bool Forces, bool Stress>
    void evaluate(const LaunchContext& ctx) const;
    internal::Setfl tables_;
    internal::Setfl::Triangle dipole_, quadrupole_;
};
} // namespace ATV::cpu
