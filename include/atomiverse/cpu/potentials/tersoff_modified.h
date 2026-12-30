/// @file cpu/potentials/tersoff_modified.h
/// @brief Modified Tersoff bond-order potential in metal units.
#pragma once

#include <array>
#include <map>
#include <string>
#include <vector>

#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"

namespace ATV::cpu
{

/// @brief Kumagai et al. (2007) directed bonds with species from the Frame atomic numbers.
class TersoffModified : public Potential, public NeighborConsumer
{
  public:
    /// @brief Read one record per ordered triple of selected elements.
    /// @param text Modified Tersoff table with 17 coefficients per triple (eV, angstrom).
    /// Append a signed repulsive offset c0 (eV) to every triple for MODC.
    /// The reader rejects a token stream that fits both record widths.
    /// Use nonnumeric element labels to avoid ambiguity.
    /// @param mapping Atomic number to unique file label.
    /// @param shift Amount added to each radial distance (angstrom).
    TersoffModified(const std::string& text, const std::map<int, std::string>& mapping, double shift = 0);

    /// @brief Interaction range including the distance shift.
    /// @return Required neighbor cutoff in angstrom, excluding skin.
    [[nodiscard]] AccReal neighbor_cutoff() const override { return cutoff_; }
    [[nodiscard]] std::string name() const override { return "tersoff/modified"; }
    [[nodiscard]] NeighborListMode neighbor_list_mode() const override { return NeighborListMode::Full; }
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override
    {
        static constexpr std::array fields = {GhostField::read_stable(kAtom_tag, "TersoffModified"),
                                              GhostField::read_stable(kAtom_atomic_number, "TersoffModified")};
        return fields;
    }
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

  private:
    struct Triple
    {
        double m, lambda3, h, eta, beta, lambda2, B, R, D, lambda1, A, n, c1, c2, c3, c4, c5, c0;
        double cut, width, high;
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
