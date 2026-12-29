#pragma once

#include "atomiverse/core/ewald_2d.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/potentials/pair_loop.h"
#include <array>
#include <complex>
#include <optional>
#include <vector>

namespace ATV::cpu
{
/// @brief Complete point-charge electrostatics for a neutral orthorhombic slab.
/// Periodic in x and y only. Use once with a half list and no other Coulomb
/// or k-space term. The z image count tracks open motion. Rebuild
/// before the occupied span grows by more than 1/alpha. No bonded exclusions
/// or neutralizing background.
class Ewald2D final : public Potential, public NeighborConsumer
{
  public:
    /// @brief Set the real-space split and reciprocal truncation.
    /// @param alpha Screening coefficient [inverse run length].
    /// @param cutoff Real cutoff [run length], below half either planar period.
    /// @param accuracy Dimensionless reciprocal tail threshold. Choose alpha
    /// and cutoff separately to suppress the omitted erfc tail.
    Ewald2D(double alpha, double cutoff, double accuracy = 1e-16);
    /// @brief Identify the complete interaction.
    /// @return Component name.
    [[nodiscard]] std::string name() const override { return "ewald/2d"; }
    /// @brief Request the driver’s half neighbor list.
    /// @return This consumer.
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    /// @brief Report real-space reach.
    /// @return Cutoff in run length units.
    [[nodiscard]] AccReal neighbor_cutoff() const override { return cutoff_; }
    /// @brief Specify fields read on neighbor images.
    /// @return Stable charge requirement.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override
    {
        static constexpr std::array fields = {GhostField::read_stable(kAtom_charge, "Ewald2D")};
        return fields;
    }
    /// @brief Validate the slab and reserve reciprocal scratch.
    /// @param ctx Driver build context.
    void build(const BuildContext& ctx) override;
    /// @brief Add energy, requested forces and extensive virial.
    /// @param ctx Driver launch context.
    void launch(const LaunchContext& ctx) override;

  private:
    double alpha_, cutoff_, accuracy_;
    double lx_ = 0, ly_ = 0, span_ = 0;
    int count_ = 0;
    md::PairLoop loop_;
    std::optional<ATV::longrange::SlabQuadrature> grid_;
    using Phase = std::complex<double>;
    std::vector<double> open_z_;
    std::vector<Phase> normal_;
    struct Partial
    {
        std::vector<Phase> planar, phase;
        std::vector<std::array<double, 3>> force;
        double energy{}, xx{}, yy{}, xy{};
    };
    std::vector<Partial> partials_;
};
} // namespace ATV::cpu
