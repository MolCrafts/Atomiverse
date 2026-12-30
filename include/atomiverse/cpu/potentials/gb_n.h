#pragma once
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/ghost_contract.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/potentials/internal/gb_n.h"
#include "atomiverse/potentials/internal/gb_obc2.h"
#include <array>
#include <numbers>
#include <span>
#include <vector>

namespace ATV::cpu
{
namespace internal
{
struct ObcWalk;
}

/// @brief Single-rank zero-salt GBn generalized Born solvent with ACE surface energy.
/// Every pair participates regardless of special bonds. Use distinct positions.
/// Finite cutoffs exclude the boundary. Use a half list with an interaction
/// cutoff at least as large as the GBn cutoff. Equal cutoffs permit zero
/// skin. NoCutoff requires a half list covering the entire unwrapped solute. Results persist until the next evaluation.
class GbN final : public Potential, public NeighborConsumer
{
  public:
    /// @brief Select the displacement and neighbor convention.
    using Mode = potentials::internal::ObcModel::Mode;
    /// @brief Construct a solvent model indexed by zero-based atom type.
    /// @param radii Intrinsic radii from 1 to 2 Å inclusive, in run lengths.
    /// @param scales Dimensionless screening factors.
    /// @param mode Pair traversal convention.
    /// @param cutoff Run length units, zero for NoCutoff.
    /// @param solute Relative solute permittivity.
    /// @param solvent Relative solvent permittivity.
    /// @param gamma ACE coefficient in kJ/mol/nm².
    GbN(std::vector<double> radii, std::vector<double> scales, Mode mode = Mode::NoCutoff, double cutoff = 0,
        double solute = 1, double solvent = 78.3, double gamma = 28.3919551 / (4 * std::numbers::pi));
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
    /// @return The style name gb/n.
    [[nodiscard]] std::string name() const override { return "gb/n"; }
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
        static constexpr std::array fields = {GhostField::read_stable(kAtom_charge, "GbN"),
                                              GhostField::read_stable(kAtom_type, "GbN"),
                                              GhostField::read_stable(kAtom_tag, "GbN")};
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
    std::vector<size_t> radius_ids_;
    std::vector<internal::GbNeck> necks_;
    size_t stride_ = 0;
    double inv_angstrom_ = 0;
    std::vector<TagInt> tags_;
    std::vector<double> born_, chain_, partials_;
    std::vector<Vec3> offsets_; ///< Lattice shift from each wrapped atom to the whole solute.
    double polar_ = 0, ace_ = 0;
};
} // namespace ATV::cpu
