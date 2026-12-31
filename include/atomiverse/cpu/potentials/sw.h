/// @file cpu/potentials/sw.h
/// @brief cpu::StillingerWeber — the engine's first three-body force style.
///
/// Each thread owns its force buffer and walks a shortened neighbor list; the
/// radial and angular coefficients are fused per type triple.
#pragma once

#include <array>
#include <cmath>
#include <map>
#include <optional>
#include <string_view>
#include <tuple>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "atomiverse/cpu/potentials/internal/sw_angle_table.h"
#include "atomiverse/molpy.hpp"
#include "atomiverse/potentials/internal/sw_tables.h"

namespace ATV::cpu
{

/// @brief Stillinger-Weber parameterization for one element (lookup, no parsing).
///
/// @see potentials/internal/sw_tables.h for the functional form and the published values.
class SWPotential
{
  public:
    /// @brief Look up a Stillinger-Weber parameterization.
    /// @param element Chemical element (molpy periodic-table enum).
    /// @param name Parameterization name, e.g. `"stillinger-weber"`.
    /// @throws std::out_of_range if the (element, name) pair is not tabulated.
    SWPotential(molrs::Element element, std::string_view name);

    /// @brief Cutoff `a * sigma` [Angstrom]. Both terms vanish identically here.
    [[nodiscard]] double cutoff() const { return potentials::internal::sw_si.cutoff; }

    /// @brief Two-body energy phi2(r) [eV]. Zero at and beyond the cutoff.
    /// @param r Separation [Angstrom].
    [[nodiscard]] double phi2(double r) const { return potentials::internal::sw_si.pair[0][0].two_body(r, nullptr); }

    /// @brief d(phi2)/dr [eV/Angstrom]. Zero at and beyond the cutoff.
    /// @param r Separation [Angstrom].
    [[nodiscard]] double dphi2(double r) const
    {
        double derivative = 0.0;
        potentials::internal::sw_si.pair[0][0].two_body(r, &derivative);
        return derivative;
    }

    /// @brief Three-body radial factor exp(gamma*sigma/(r - a*sigma)).
    /// @param r Leg length [Angstrom].
    [[nodiscard]] double g(double r) const
    {
        const double rc = cutoff();
        if (r >= rc)
            return 0.0;
        return std::exp(potentials::internal::sw_si.pair[0][0].gamma_sigma / (r - rc));
    }

    /// @brief d(g)/dr [1/Angstrom].
    /// @param r Leg length [Angstrom].
    [[nodiscard]] double dg(double r) const
    {
        const double rc = cutoff();
        if (r >= rc)
            return 0.0;
        return g(r) * (-potentials::internal::sw_si.pair[0][0].gamma_sigma / ((r - rc) * (r - rc)));
    }

    /// @brief Three-body strength lambda * eps [eV].
    [[nodiscard]] double lambda_eps() const { return potentials::internal::sw_si.angle[0][0][0].lambda_eps; }
    /// @brief Tetrahedral reference cosine of the silicon parameter set.
    /// @return Dimensionless cosine rounded to -0.333333333333.
    [[nodiscard]] double cos_theta0() const { return potentials::internal::sw_si.angle[0][0][0].cosine; }
};

/// @brief Stillinger-Weber three-body force style for silicon or GaN.
///
/// For each atom `i` the angular term enumerates every unordered pair `(j,k)` of
/// `i`'s neighbours. That enumeration is only possible over a **full** list: a half
/// list gives `i` only the half of its neighbours that happened to land in its own
/// CSR row, so most triplets at `i` would be invisible. The consumer declares
/// `NeighborListMode::Full`; its two-body term selects each pair once by tag.
///
/// Like `cpu::EAM`, this is a `Potential + NeighborConsumer` bound with
/// `.on(md::Phase::force).add(...)`. Owned centres use full neighbour rows;
/// ghost force contributions reverse to owners.
class StillingerWeber : public cpu::Potential, public cpu::NeighborConsumer
{
  public:
    /// @brief Ordered (centre, lower-tag neighbour, other neighbour) rows. Each holds
    /// degrees, eV, signed eV/degree, grid size, mode and optional end slopes [eV/degree²].
    using AngleTables = std::map<std::tuple<std::string, std::string, std::string>, internal::SWAngleTable::Samples>;

    /// @brief Evaluate the single-element silicon potential.
    /// @param threebody Include angular interactions.
    /// @param potential Parameterization (constructed by lookup).
    /// @param angle_tables Optional Si,Si,Si table replacing the angular penalty. Requires threebody.
    explicit StillingerWeber(SWPotential potential, bool threebody = true,
                             const std::optional<AngleTables>& angle_tables = std::nullopt);

    /// @brief Select the binary Bere–Serra potential by name.
    /// @param name "GaN" requires kAtom_atomic_number = 31 or 7 on each atom.
    /// @param threebody Include angular interactions.
    /// @param angle_tables Optional complete ordered Ga,N tables replacing the angular penalties. Requires threebody.
    explicit StillingerWeber(std::string_view name, bool threebody = true,
                             const std::optional<AngleTables>& angle_tables = std::nullopt);

    [[nodiscard]] std::string name() const override { return "sw"; }
    /* role via Potential/kind base */

    /// @brief Cutoff the neighbor list must cover [Angstrom] — `a * sigma`.
    [[nodiscard]] AccReal neighbor_cutoff() const override { return table_->cutoff; }
    [[nodiscard]] NeighborListMode neighbor_list_mode() const override { return NeighborListMode::Full; }
    [[nodiscard]] const cpu::NeighborConsumer* as_neighbor_consumer() const override { return this; }

    static constexpr std::array kGhosts = {
        GhostField::read_stable(kAtom_tag, "StillingerWeber"),
        GhostField::read_stable(kAtom_atomic_number, "StillingerWeber"),
    };
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override
    {
        return std::span{kGhosts}.first(table_ == &potentials::internal::sw_gan ? 2 : 1);
    }

    void build(const cpu::BuildContext& ctx) override;
    void launch(const cpu::LaunchContext& ctx) override;

  private:
    const potentials::internal::SWTable* table_;
    bool threebody_;
    std::vector<internal::SWAngleTable> grids_;
    void fit_angles(const AngleTables& tables, std::span<const std::string> labels);
    template <bool Tabulated>
    void evaluate(const cpu::LaunchContext& ctx);
};

} // namespace ATV::cpu
