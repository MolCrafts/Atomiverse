#pragma once
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/ghost_contract.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/potentials/internal/gb_obc2.h"
#include <array>
#include <span>
#include <vector>

namespace ATV::cpu
{
namespace internal
{
struct ObcWalk;
}

/// @brief Single-rank OBC-II generalized Born solvent with ACE surface energy.
/// Every pair participates regardless of special bonds. Use distinct positions.
/// NoCutoff needs a half list covering all unwrapped pairs.
/// Finite cutoffs include the boundary. Use a half list with cutoff plus
/// skin strictly greater than the OBC-II cutoff. Keep nonperiodic coordinates
/// inside the simulation box. Results persist until the next evaluation.
class GbObc2 final : public Potential, public NeighborConsumer
{
  public:
    /// @brief Select the displacement and neighbor convention.
    using Mode = potentials::internal::ObcModel::Mode;
    /// @brief Construct a solvent model indexed by zero-based atom type.
    /// @param radii Intrinsic radii in run length units.
    /// @param scales Dimensionless screening factors.
    /// @param mode Pair traversal convention.
    /// @param cutoff Run length units, zero for NoCutoff.
    /// @param solute Relative solute permittivity.
    /// @param solvent Relative solvent permittivity.
    /// @param gamma ACE coefficient in kJ/mol/nm².
    /// @param kappa Nonnegative inverse screening length in inverse run lengths, zero for no salt.
    GbObc2(std::vector<double> radii, std::vector<double> scales, Mode mode = Mode::NoCutoff, double cutoff = 0,
           double solute = 1, double solvent = 78.3, double gamma = 2.25936, double kappa = 0);
    /// @brief Inverse screening length.
    /// @return Nonnegative value in inverse run lengths.
    [[nodiscard]] double kappa() const { return model_.kappa; }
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
    [[nodiscard]] std::string name() const override { return "gb/obc2"; }
    [[nodiscard]] AccReal neighbor_cutoff() const override { return model_.cutoff; }
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    [[nodiscard]] bool requires_tag_index() const override { return model_.mode == Mode::CutoffPeriodic; }
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override
    {
        static constexpr std::array fields = {GhostField::read_stable(kAtom_charge, "GbObc2"),
                                              GhostField::read_stable(kAtom_type, "GbObc2"),
                                              GhostField::read_stable(kAtom_tag, "GbObc2")};
        return fields;
    }
    void build(const BuildContext& /*ctx*/) override;
    void launch(const LaunchContext& /*ctx*/) override;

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
