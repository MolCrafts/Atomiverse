/// @file cpu/multiscale/internal/projected_slab.h
/// @brief Mass projection of a periodic elastic slab in the atomic Verlet step.
#pragma once

#include <optional>
#include <span>
#include <string>
#include <vector>

#include "atomiverse/cpu/component/timestep_protocol.h"
#include "atomiverse/cpu/multiscale/internal/midpoint_correction.h"
#include "atomiverse/cpu/multiscale/internal/modal_projection.h"
#include "atomiverse/cpu/multiscale/internal/nodal_force.h"
#include "atomiverse/cpu/multiscale/internal/slab_elasticity.h"

namespace ATV::cpu::multiscale::internal
{

/// A fixed overlap on a double-precision unit lattice in reduced units. Use ordinary velocity
/// Verlet, a complete Frame and a box periodic only along y and z. Supply
/// the atom forces with the same partition as the masses in axial_weights.
///
/// The ties block holds just the atom tags of the 17 overlap planes in
/// lattice order (z fastest, then y). The first node is the reference
/// origin of both grids. The nodes block holds 10 to 137 planes at spacing
/// two in the same order, with free, unloaded displacement unknowns,
/// velocities and tie forces. The first nine planes meet the atoms.
/// At setup each atom must be within half a lattice spacing per axis of
/// its moving site, up to periodic images. Only the weak gap must vanish.
/// The solid potential enters kEnergy. Kinetic energy and stress reported
/// for the atoms do not include the solid. Use one instance per simulation.
class ProjectedSlab final : public NodalForce, public TimestepConsumer
{
  public:
    /// @param alpha Atomic fractions [1] of 16 axial slabs, as in axial_weights.
    /// @param ny Number of fine sites along y, even and in [4, 24].
    /// @param nz Number of fine sites along z, even and in [4, 24].
    /// @param blend Lattice fraction [1] of the coarse stiffness, as in SlabElasticity.
    /// @param longitudinal Curvature coefficient [1] along the difference axis.
    /// @param transverse Curvature coefficient [1] normal to the difference axis.
    /// @param midpoint Optional symmetric pairs [1] for MidpointCorrection.
    /// @param rule Face midpoint rule. Cross requires nonempty midpoint weights.
    /// Stability of the stiffness, correction and timestep is the caller's responsibility.
    ProjectedSlab(std::span<const double> alpha, int ny, int nz, double blend, double longitudinal, double transverse,
                  std::span<const double> midpoint = {}, MidpointRule rule = MidpointRule::Product);

    [[nodiscard]] std::string name() const override { return "projected_slab"; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override;
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    [[nodiscard]] bool requires_tag_index() const override { return true; }
    [[nodiscard]] bool supports_input_changes(InputChange changes) const override;
    TimestepConsumer* as_timestep_consumer() override { return this; }
    [[nodiscard]] bool timestep_required() const override { return true; }
    [[nodiscard]] bool supports_adaptive_timestep() const override { return false; }
    void set_timestep(double timestep) override;
    void build(const BuildContext& ctx) override;
    void invalidate_inputs(InputChange changes, const BuildContext& ctx) override;
    void initialize_forces(const LaunchContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

    /// Nodal masses [mass] after build, in Frame order. All views are
    /// borrowed until the next call to the driver.
    [[nodiscard]] std::span<const double> masses() const;
    /// Nodal accelerations [length/time²] used for the two adjacent half-kicks.
    [[nodiscard]] std::span<const Vec3> accelerations() const { return acceleration_; }
    /// Constraint forces [force] in tie order at the last force evaluation.
    [[nodiscard]] std::span<const Vec3> atom_reactions() const { return reaction_; }
    /// Elastic potential [energy] at the last force evaluation.
    [[nodiscard]] double last_energy() const { return energy_; }
    /// Number of successful force projections since build, including initialization.
    [[nodiscard]] BigInt force_evaluations() const { return evaluations_; }

  private:
    [[nodiscard]] bool projects_nodes_() const override { return true; }
    void resolve_(const Frame& frame);
    void check_inputs_(const Frame& frame);
    void check_gap_(const Frame& frame);
    void project_velocity_(Frame& frame);
    void restore_velocity_(Frame& frame) const;
    void assemble_(Frame& frame);
    void advance_(Frame& frame, bool drift);

    ModalProjection projection_;
    AxialWeights weights_;
    int ny_, nz_, plane_, face_;
    double blend_, longitudinal_, transverse_;
    MidpointRule rule_;
    std::vector<double> midpoint_;
    std::optional<SlabElasticity> solid_;
    std::optional<MidpointCorrection> correction_;
    std::vector<int> row_;
    std::vector<Vec3> atoms_, nodes_, atom_change_, node_change_, trial_, extra_;
    std::vector<Vec3> acceleration_, reaction_;
    std::vector<Vec3> old_atoms_, old_nodes_;
    double dt_ = 0, energy_ = 0;
    BigInt evaluations_ = 0;
    bool initial_velocity_ = true;
};

} // namespace ATV::cpu::multiscale::internal
