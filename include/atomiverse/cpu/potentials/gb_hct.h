#pragma once
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/ghost_contract.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/potentials/internal/gb_obc2.h"
#include <array>
#include <numbers>
#include <optional>
#include <span>
#include <vector>

namespace ATV::cpu
{
namespace internal
{
struct ObcWalk;
}

/// @brief Single-rank zero-salt HCT generalized Born solvent with ACE surface energy.
/// Every pair participates regardless of special bonds. Use distinct positions.
/// Finite cutoffs exclude the boundary. Use a half list with an interaction
/// cutoff at least as large as the HCT cutoff. Equal cutoffs permit zero
/// skin. NoCutoff requires a half list covering the entire unwrapped solute. Results persist until the next evaluation.
class GbHct final : public Potential, public NeighborConsumer
{
  public:
    /// @brief Select the displacement and neighbor convention.
    using Mode = potentials::internal::ObcModel::Mode;
    /// @brief Construct a solvent model indexed by zero-based atom type.
    /// @param radii Intrinsic radii greater than 0.009 nm, in run lengths.
    /// @param scales Dimensionless screening factors.
    /// @param mode Pair traversal convention.
    /// @param cutoff Finite positive distance in run lengths for cutoff modes. Omit for NoCutoff.
    /// @param solute Relative solute permittivity.
    /// @param solvent Relative solvent permittivity.
    /// @param gamma ACE coefficient in kJ/mol/nm².
    GbHct(std::vector<double> radii, std::vector<double> scales, Mode mode = Mode::NoCutoff,
          std::optional<double> cutoff = std::nullopt, double solute = 1, double solvent = 78.3,
          double gamma = 28.3919551 / (4 * std::numbers::pi));
    /// @brief Intrinsic radii indexed by atom type.
    /// @return Radii in run lengths before applying the offset.
    [[nodiscard]] std::span<const double> radii() const { return model_.radii; }
    /// @brief Screening factors indexed by atom type.
    /// @return Dimensionless multipliers of the offset radii.
    [[nodiscard]] std::span<const double> scales() const { return model_.scales; }
    /// @brief Configured pair traversal.
    /// @return Cutoff and periodicity convention.
    [[nodiscard]] Mode mode() const { return model_.mode; }
    /// @brief Configured solvent cutoff.
    /// @return Distance in run lengths, or std::nullopt for NoCutoff.
    [[nodiscard]] std::optional<double> cutoff() const
    {
        return mode() == Mode::NoCutoff ? std::nullopt : std::optional{model_.cutoff};
    }
    /// @brief Solute dielectric constant.
    /// @return Relative permittivity.
    [[nodiscard]] double solute() const { return model_.solute; }
    /// @brief Solvent dielectric constant.
    /// @return Relative permittivity.
    [[nodiscard]] double solvent() const { return model_.solvent; }
    /// @brief ACE surface coefficient.
    /// @return Surface tension in kJ/mol/nm².
    [[nodiscard]] double gamma() const { return model_.gamma; }
    /// @brief Last Born radii.
    /// @return Run lengths in owned Frame row order, paired with radius_tags().
    [[nodiscard]] std::span<const double> born_radii() const { return born_; }
    /// @brief Atom identifiers for born_radii().
    /// @return Tags in the order of the last evaluation.
    [[nodiscard]] std::span<const TagInt> radius_tags() const { return tags_; }
    /// @brief Last polar contribution.
    /// @return Energy in run units.
    [[nodiscard]] double polar_energy() const { return polar_; }
    /// @brief Last nonpolar contribution.
    /// @return Energy in run units.
    [[nodiscard]] double ace_energy() const { return ace_; }
    /// @brief Identify this potential.
    /// @return The style name gb/hct.
    [[nodiscard]] std::string name() const override { return "gb/hct"; }
    /// @brief Report the required neighbor range.
    /// @return Cutoff in run lengths, zero for all pairs.
    [[nodiscard]] AccReal neighbor_cutoff() const override { return model_.cutoff; }
    /// @brief Expose the neighbor requirement.
    /// @return This consumer in every mode.
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    /// @brief Require all owned particles on one rank.
    /// @return Always true.
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    /// @brief Resolve periodic images by tag.
    /// @return True for periodic cutoffs.
    [[nodiscard]] bool requires_tag_index() const override { return model_.mode == Mode::CutoffPeriodic; }
    /// @brief Declare image data.
    /// @return Stable charge, type and tag fields.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override
    {
        static constexpr std::array fields = {GhostField::read_stable(kAtom_charge, "GbHct"),
                                              GhostField::read_stable(kAtom_type, "GbHct"),
                                              GhostField::read_stable(kAtom_tag, "GbHct")};
        return fields;
    }
    /// @brief Allocate per-thread storage and convert type parameters.
    /// @param ctx Driver setup context.
    void build(const BuildContext& ctx) override;
    /// @brief Accumulate solvent contributions for the current frame.
    /// @param ctx Driver evaluation context.
    void launch(const LaunchContext& ctx) override;

  private:
    friend struct internal::ObcWalk;
    potentials::internal::ObcModel model_;
    double k_ = 0;
    std::vector<potentials::internal::ObcType> types_;
    std::vector<TagInt> tags_;
    std::vector<double> born_, chain_, partials_;
    std::vector<Vec3> offsets_; ///< Lattice shift from each wrapped atom to the whole solute.
    double polar_ = 0, ace_ = 0;
};
} // namespace ATV::cpu
