#pragma once

#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/observer.h"
#include "atomiverse/cpu/longrange/ewald_sum.h"

namespace ATV::cpu
{
/// @brief Direct 3D Ewald interaction of the two low bits of atoms.group_mask.
///
/// Publishes kEwaldGroupEnergy and kEwaldGroupForce (force on bit 1 from bit 2).
/// Shared pairs contribute energy once. All special weights are unity.
/// Use with a half neighbor list in a single-rank Evaluate pass.
class EwaldGroupGroup final : public Observer, public NeighborConsumer
{
  public:
    /// @brief Analytic erfc or Abramowitz–Stegun 7.1.26 for real pairs.
    enum class Screening
    {
        exact,
        as26
    };

    /// @param alpha Ewald splitting parameter [1/length].
    /// @param cutoff Real-space cutoff [length].
    /// @param accuracy Reciprocal Gaussian threshold in (0,1).
    /// @param boundary Include the uniform neutralizing background energy.
    /// @param screening Real-space screening convention.
    EwaldGroupGroup(double alpha, double cutoff, double accuracy = 1e-5, bool boundary = true,
                    Screening screening = Screening::exact);

    /// @return Ewald split [1/length].
    [[nodiscard]] double alpha() const { return sum_.alpha(); }
    /// @return Reciprocal Gaussian threshold.
    [[nodiscard]] double accuracy() const { return sum_.accuracy(); }
    /// @return Whether background energy is included.
    [[nodiscard]] bool boundary() const { return boundary_; }
    /// @return Real-space screening convention.
    [[nodiscard]] Screening screening() const { return screening_; }
    /// @return Required real-space cutoff [length].
    [[nodiscard]] AccReal neighbor_cutoff() const override { return cutoff_; }
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    [[nodiscard]] std::string name() const override { return "ewald_group_group"; }
    [[nodiscard]] std::string_view standalone_output() const override { return kEwaldGroupEnergy.key; }
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override;
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

  private:
    struct Group
    {
        std::vector<StorageReal> x, y, z, q;
        std::vector<double> re, im;
    };
    longrange::EwaldSum sum_;
    double cutoff_;
    bool boundary_;
    Screening screening_;
    std::array<Group, 3> groups_;
    longrange::EwaldPhases phases_;
    MetaMap pending_;
};
} // namespace ATV::cpu
