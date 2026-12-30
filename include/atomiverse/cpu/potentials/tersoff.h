/// @file cpu/potentials/tersoff.h
/// @brief Original Tersoff bond-order potential in metal units.
#pragma once

#include <array>
#include <map>
#include <string>
#include <vector>

#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"

namespace ATV::cpu
{

/// @brief Directed Tersoff bonds with species from the Frame atomic numbers.
class Tersoff : public Potential, public NeighborConsumer
{
  public:
    /// @brief Read one record per ordered triple of selected elements.
    /// @param text LAMMPS tersoff file contents (eV, angstrom).
    /// @param mapping Atomic number to unique file label.
    /// @param shift Amount added to each radial distance (angstrom).
    Tersoff(const std::string& text, const std::map<int, std::string>& mapping, double shift = 0);

    /// @brief Interaction range including the distance shift.
    /// @return Required neighbor cutoff in angstrom, excluding skin.
    [[nodiscard]] AccReal neighbor_cutoff() const override { return cutoff_; }
    [[nodiscard]] std::string name() const override { return "tersoff"; }
    [[nodiscard]] NeighborListMode neighbor_list_mode() const override { return NeighborListMode::Full; }
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override
    {
        static constexpr std::array fields = {GhostField::read_stable(kAtom_tag, "Tersoff"),
                                              GhostField::read_stable(kAtom_atomic_number, "Tersoff")};
        return fields;
    }
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

  private:
    struct Triple
    {
        double m, gamma, lambda3, c2, d2, h, n, beta, lambda2, B, R, D, lambda1, A;
        double cut, width, angular, high, low;
        template <bool Derivatives>
        [[nodiscard]] std::pair<double, double> cutoff(double r) const;
        template <bool Derivatives>
        [[nodiscard]] std::pair<double, double> order(double zeta) const;
        template <bool Derivatives>
        [[nodiscard]] std::pair<double, double> angle(double cosine) const;
    };
    std::array<int, 119> index_{};
    int count_ = 0;
    std::vector<Triple> table_;
    double shift_, cutoff_ = 0;
};

} // namespace ATV::cpu
