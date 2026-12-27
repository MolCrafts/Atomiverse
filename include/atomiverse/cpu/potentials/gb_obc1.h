#pragma once
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/ghost_contract.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/potentials/internal/gb_obc2.h"
#include <array>
#include <numbers>
#include <span>
#include <vector>

namespace ATV::cpu {
namespace internal {
struct ObcWalk;
}

/// @brief Single-rank zero-salt OBC-I generalized Born solvent with ACE surface energy.
/// Every pair participates regardless of special bonds. Use distinct positions.
/// Finite cutoffs exclude the boundary. Use a half list with cutoff plus
/// skin at least the OBC-I cutoff. Keep nonperiodic coordinates
/// inside the simulation box. Results persist until the next evaluation.
class GbObc1 final : public Potential, public NeighborConsumer {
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
    GbObc1(std::vector<double> radii, std::vector<double> scales,
           Mode mode = Mode::NoCutoff, double cutoff = 0, double solute = 1,
           double solvent = 78.3,
           double gamma = 28.3919551 / (4 * std::numbers::pi));
    /// @brief Last Born radii.
    /// @return Run lengths in owned Frame row order, paired with radius_tags().
    std::span<const double> born_radii() const { return born_; }
    /// @brief Atom identifiers for born_radii().
    /// @return Tags in the order of the last evaluation.
    std::span<const TagInt> radius_tags() const { return tags_; }
    /// @brief Last polar contribution.
    /// @return Energy in run units.
    double polar_energy() const { return polar_; }
    /// @brief Last nonpolar contribution.
    /// @return Energy in run units.
    double ace_energy() const { return ace_; }
    std::string name() const override { return "gb/obc1"; }
    AccReal neighbor_cutoff() const override { return model_.cutoff; }
    const NeighborConsumer* as_neighbor_consumer() const override {
        return model_.cutoff > 0 ? this : nullptr;
    }
    bool requires_full_frame() const override { return true; }
    bool requires_tag_index() const override {
        return model_.mode == Mode::CutoffPeriodic;
    }
    std::span<const GhostField> declare_ghosts() const override {
        static constexpr std::array fields = {
            GhostField::read_stable(kAtom_charge, "GbObc1"),
            GhostField::read_stable(kAtom_type, "GbObc1"),
            GhostField::read_stable(kAtom_tag, "GbObc1")};
        return fields;
    }
    void build(const BuildContext&) override;
    void launch(const LaunchContext&) override;

  private:
    friend struct internal::ObcWalk;
    potentials::internal::ObcModel model_;
    double k_ = 0;
    std::vector<potentials::internal::ObcType> types_;
    std::vector<TagInt> tags_;
    std::vector<double> born_, chain_, partials_;
    double polar_ = 0, ace_ = 0;
};
} // namespace ATV::cpu
