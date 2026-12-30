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
///
/// On each topology rebuild, evaluation throws `std::runtime_error` if an
/// owned atom's `num_bond` is outside the inclusive range [0, `bond_per_atom`].
/// A raw bond type without a coefficient row raises `std::invalid_argument`.
class BondNanotubeStretch final : public BondHarmonic
{
  public:
    /// @brief Carbon (n, m, r0) or custom (K, r0) in run units.
    using Row = std::variant<std::tuple<int, int, double>, std::pair<double, double>>;

    /// @brief Supply a row for each raw bond type, starting at zero.
    /// @param rows Nonnegative chiral indices (not both zero) or positive K [energy/length²],
    ///             and positive rest length r0 [length]. Carbon rows require physical units.
    explicit BondNanotubeStretch(const std::vector<Row>& rows);

    /// @brief Identify the axial stretch evaluator.
    /// @return The component identifier `nanotube_stretch`.
    [[nodiscard]] std::string name() const override { return "nanotube_stretch"; }

    /// @brief Convert carbon axial rigidity from eV/Å to run force units and set K = A/(2 r0).
    /// @param ctx Driver setup context providing the run units and Frame for bond storage.
    /// @throws std::invalid_argument If carbon rows lack a physical unit scale or the
    ///         converted stiffness is nonfinite or nonpositive.
    void build(const BuildContext& ctx) override;

  private:
    // Raw type and axial rigidity [eV/Å]. Custom rows stay in the harmonic tables.
    std::vector<std::pair<std::size_t, double>> carbon_;
};
} // namespace ATV::cpu
