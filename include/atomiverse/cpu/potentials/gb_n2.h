#pragma once
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/ghost_contract.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/potentials/internal/gb_obc2.h"
#include <array>
#include <optional>
#include <span>
#include <vector>

namespace ATV::cpu
{
namespace internal
{
struct ObcWalk;
}

/// @brief Single-rank zero-salt GB-Neck2 implicit solvent with optional ACE.
/// All atoms screen, including bonded and neutral atoms. Supply a half list
/// spanning the entire nonperiodic solute for NoCutoff. Finite modes require
/// list coverage to the cutoff and exclude its boundary.
class GbN2 final : public Potential, public NeighborConsumer
{
  public:
    /// @brief Select the displacement and neighbor convention.
    using Mode = potentials::internal::ObcModel::Mode;
    /// @brief Construct a solvent model indexed by zero-based atom type.
    /// @param radii Intrinsic radii in run lengths, equivalent to 1–2 Å inclusive.
    /// @param scales Signed dimensionless screening factors.
    /// @param alpha Linear coefficients of the dimensionless radius transform.
    /// @param beta Quadratic coefficients (subtracted).
    /// @param gamma Cubic coefficients.
    /// @param mode Pair traversal convention.
    /// @param cutoff Interaction cutoff in run lengths, omitted for NoCutoff.
    /// @param solute Relative solute permittivity.
    /// @param solvent Relative solvent permittivity.
    /// @param ace Include the ACE surface energy.
    GbN2(std::vector<double> radii, std::vector<double> scales, std::vector<double> alpha, std::vector<double> beta,
         std::vector<double> gamma, Mode mode = Mode::NoCutoff, std::optional<double> cutoff = std::nullopt,
         double solute = 1, double solvent = 78.5, bool ace = true);
    /// @brief Intrinsic radii in run lengths.
    /// @return A copy in atom type order.
    [[nodiscard]] std::vector<double> radii() const { return parameters(&Type::radius); }
    /// @brief Signed screening factors.
    /// @return A copy in atom type order.
    [[nodiscard]] std::vector<double> scales() const { return parameters(&Type::screen); }
    /// @brief Linear transform coefficients.
    /// @return A copy in atom type order.
    [[nodiscard]] std::vector<double> alpha() const { return parameters(&Type::alpha); }
    /// @brief Quadratic transform coefficients.
    /// @return A copy in atom type order.
    [[nodiscard]] std::vector<double> beta() const { return parameters(&Type::beta); }
    /// @brief Cubic transform coefficients.
    /// @return A copy in atom type order.
    [[nodiscard]] std::vector<double> gamma() const { return parameters(&Type::gamma); }
    /// @brief Interaction cutoff in run lengths, absent for NoCutoff.
    /// @return The value selected at construction.
    [[nodiscard]] std::optional<double> cutoff() const { return model_.cutoff; }
    /// @brief Relative solute permittivity.
    /// @return The value selected at construction.
    [[nodiscard]] double solute() const { return model_.solute; }
    /// @brief Relative solvent permittivity.
    /// @return The value selected at construction.
    [[nodiscard]] double solvent() const { return model_.solvent; }
    /// @brief Whether the ACE surface energy is included.
    /// @return The value selected at construction.
    [[nodiscard]] bool ace() const { return model_.ace; }
    /// @brief Report the displacement convention.
    /// @return The mode chosen at construction.
    [[nodiscard]] Mode mode() const { return model_.mode; }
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
    /// @return The style name gb/n2.
    [[nodiscard]] std::string name() const override { return "gb/n2"; }
    /// @brief Report the required neighbor range.
    /// @return Cutoff in run lengths, zero for all pairs.
    [[nodiscard]] AccReal neighbor_cutoff() const override { return model_.cutoff.value_or(0); }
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
        static constexpr std::array fields = {GhostField::read_stable(kAtom_charge, "GbN2"),
                                              GhostField::read_stable(kAtom_type, "GbN2"),
                                              GhostField::read_stable(kAtom_tag, "GbN2")};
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
    struct Model
    {
        Mode mode;
        std::optional<double> cutoff;
        double solute, solvent;
        bool ace;
        double dielectric_difference{};
    } model_;
    struct Type
    {
        double radius{}, screen{}, alpha{}, beta{}, gamma{};
        double offset{}, scaled{}, area_energy{};
        size_t grid{};
    };
    [[nodiscard]] std::vector<double> parameters(double Type::* field) const;
    struct Neck
    {
        double center, amplitude;
    };
    struct NeckPair
    {
        Neck ij, ji;
    };
    std::vector<NeckPair> necks_;
    size_t width_ = 0;
    double nm_ = 0;
    template <bool derivative>
    [[nodiscard]] std::array<double, 2> screening(const Type& a, const Type& b, double r) const;
    static potentials::internal::ObcRadius radius(const Type& a, double sum);
    double k_ = 0;
    std::vector<Type> types_;
    std::vector<TagInt> tags_;
    std::vector<double> born_, chain_, partials_;
    std::vector<Vec3> offsets_; ///< Lattice shift from each wrapped atom to the whole solute.
    double polar_ = 0, ace_ = 0;
};
} // namespace ATV::cpu
