/// @file cpu/potentials/bond_nanotube_stretch.h
/// @brief Axial stretching of coarse-grained nanotube segments.
#pragma once

#include "atomiverse/cpu/potentials/bond_harmonic.h"

#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace ATV::cpu
{
/// @brief Harmonic nanotube stretch with a chirality-dependent axial rigidity.
class BondNanotubeStretch final : public BondHarmonic
{
  public:
    /// @brief Carbon (n, m, r0) or custom (K, r0) in run units.
    using Row = std::variant<std::tuple<int, int, double>, std::pair<double, double>>;

    /// @brief Supply a row for each raw bond type, starting at zero.
    /// @param rows Nonnegative chiral indices (not both zero) or positive K [energy/length²],
    ///             and positive rest length r0 [length]. Carbon rows require physical units.
    explicit BondNanotubeStretch(const std::vector<Row>& rows);

    [[nodiscard]] std::string name() const override { return "nanotube_stretch"; }
    void build(const BuildContext& ctx) override;

  private:
    // Raw type and axial rigidity [eV/Å]. Custom rows stay in the harmonic tables.
    std::vector<std::pair<std::size_t, double>> carbon_;
};
} // namespace ATV::cpu
