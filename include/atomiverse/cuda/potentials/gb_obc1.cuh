#pragma once
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cuda/component/neighbor_protocol.cuh"
#include "atomiverse/cuda/component/potential.cuh"
#include "atomiverse/potentials/internal/gb_obc2.h"
#include <memory>
#include <numbers>
#include <span>
#include <vector>

namespace ATV::cuda
{
namespace internal
{
struct ObcState;
}
/// @brief Single-device zero-salt OBC-I generalized Born solvent with ACE surface energy.
/// Every pair participates regardless of special bonds. Use distinct positions.
/// Finite cutoffs require a cluster list. Nonperiodic coordinates must remain
/// inside the simulation box. Results persist until the next evaluation.
class GbObc1 final : public Potential, public NeighborConsumer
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
    GbObc1(std::vector<double> radii, std::vector<double> scales, Mode mode = Mode::NoCutoff, double cutoff = 0,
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
    [[nodiscard]] std::string name() const override { return "gb/obc1"; }
    [[nodiscard]] double neighbor_cutoff() const override { return model_.cutoff; }
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override
    {
        return model_.cutoff > 0 ? this : nullptr;
    }
    void build(const BuildContext& /*ctx*/) override;
    void launch(const LaunchContext& /*ctx*/) override;
    void on_retrieve(const BuildContext& /*ctx*/) override;
    void destroy(const DestroyContext& /*ctx*/) override;
    ~GbObc1() override;
    GbObc1(const GbObc1&) = delete;
    GbObc1& operator=(const GbObc1&) = delete;
    GbObc1& operator=(GbObc1&&) = delete;
    GbObc1(GbObc1&&) noexcept;

  private:
    friend struct internal::ObcState;
    std::unique_ptr<internal::ObcState> state_;
    potentials::internal::ObcModel model_;
    std::vector<double> born_;
    std::vector<TagInt> tags_;
    double polar_ = 0, ace_ = 0;
};
} // namespace ATV::cuda
