/// @file cpu/multiscale/elastic_solid.h
/// @brief cpu::ElasticSolid — a finite-element solid that moves in step with
///        molecular dynamics.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "atomiverse/cpu/component/timestep_protocol.h"
#include "atomiverse/cpu/finite_element/element.h"
#include "atomiverse/cpu/finite_element/mesh.h"
#include "atomiverse/cpu/finite_element/sparse_matrix.h"
#include "atomiverse/cpu/finite_element/weak_form.h"
#include "atomiverse/cpu/frame/box.h"
#include "atomiverse/cpu/multiscale/internal/nodal_force.h"
#include "atomiverse/cpu/multiscale/internal/projected_ties.h"

namespace ATV::cpu
{

/// @brief How a moving solid exchanges momentum with atoms.
enum class SolidCoupling
{
    ExternalForces, ///< Use forces supplied by separate springs or contact.
    MassProjection, ///< Constrain the mass-weighted motion of a fixed group of atoms.
};

/// Node velocity, in the run's velocity unit.
inline constexpr std::array kNodeVelocity{fem::node_column<AccReal>("vx"), fem::node_column<AccReal>("vy"),
                                          fem::node_column<AccReal>("vz")};

/// @brief Moves an elastic mesh with the velocity Verlet step of the atoms.
///
/// The nodes carry lumped masses and feel their loads f, the elastic forces and
/// `kNodeTieForce`, from springs, contact or the group constraint. The energy
/// uᵀ K u / 2 − f · u enters `kEnergy`. The kinetic energy of the solid does
/// not enter `kKinetic`, which measures the temperature of the atoms.
/// Everything is in the units of the run, moduli in energy per volume.
///
/// With ExternalForces, all nodes, including held ones, follow barostat or
/// deformation changes of the box affinely, as the atoms do. The elastic forces and the
/// momentum of the nodes both enter `kStress`, since `kStressKinetic` belongs
/// to the atoms. The loads do not contribute. With ExternalForces, spatial
/// decomposition replicates the solid on every rank. MassProjection requires
/// a fixed box and a full frame.
///
/// @code
/// ElasticSolid solid{density};
/// solid.set_element(std::make_shared<fem::LinearTetrahedron>());
/// solid.set_weak_form(std::make_shared<fem::Elasticity>(youngs, poisson));
/// sim.set_observer_ref(solid);
/// @endcode
class ElasticSolid : public multiscale::internal::NodalForce, public TimestepConsumer
{
  public:
    /// @brief Create a solid with lumped nodal masses.
    /// @param density Density of the solid [mass/volume], or its mass per length
    ///                for segments; positive.
    /// @param coupling MassProjection uses the Frame ties directly with three
    ///        free displacement axes at every participating node. Use ordinary
    ///        velocity Verlet, a fixed cell and a full frame on each rank.
    /// @throws std::invalid_argument for an invalid density or coupling.
    explicit ElasticSolid(double density, SolidCoupling coupling = SolidCoupling::ExternalForces);

    /// @brief Report the selected coupling mode.
    /// @return How the solid exchanges momentum with atoms.
    [[nodiscard]] SolidCoupling coupling() const { return coupling_; }
    [[nodiscard]] bool requires_full_frame() const override { return coupling_ == SolidCoupling::MassProjection; }
    [[nodiscard]] bool supports_input_changes(InputChange changes) const override
    {
        return Bias::supports_input_changes(changes) &&
               (coupling_ != SolidCoupling::MassProjection || !has_input_change(changes, InputChange::Cell));
    }
    [[nodiscard]] bool requires_tag_index() const override { return coupling_ == SolidCoupling::MassProjection; }

    /// @param element The shape functions; not null.
    /// @throws std::logic_error If a mass projection is active.
    void set_element(std::shared_ptr<const fem::Element> element);
    /// @param weak_form The elastic law; not null. Its unknowns must be
    ///                  displacements.
    /// @throws std::logic_error If a mass projection is active.
    void set_weak_form(std::shared_ptr<const fem::WeakForm> weak_form);

    [[nodiscard]] std::string name() const override { return "elastic_solid"; }
    /// The first phase comes after the integrator, which may move the box. The
    /// force phase comes before that of the ties, which need the nodes
    /// where the box has taken them. The end of the step comes after the
    /// barostats and before the recorders.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override;

    TimestepConsumer* as_timestep_consumer() override { return this; }
    [[nodiscard]] bool supports_adaptive_timestep() const override { return false; }
    [[nodiscard]] bool timestep_required() const override { return true; }
    /// @throws std::logic_error If the timestep changes during a mass projection.
    void set_timestep(double timestep) override;

    /// @throws std::logic_error if the element, the weak form or the timestep
    ///         is missing or a mass projection is already active.
    /// @throws std::invalid_argument for an unusable mesh, a timestep at
    ///         which the solid is certain to be unstable, or an rRESPA run.
    void build(const BuildContext& ctx) override;
    void initialize_forces(const LaunchContext& ctx) override;
    void launch(const LaunchContext& ctx) override;
    void invalidate_inputs(InputChange changes, const BuildContext& ctx) override;
    void destroy(const DestroyContext& /*ctx*/) override { projection_.reset(); }

    /// @return Elastic energy less the work of the loads, at the last force
    ///         evaluation [energy].
    [[nodiscard]] double last_energy() const { return energy_; }
    /// @return Kinetic energy of the solid after the last step [energy].
    [[nodiscard]] double last_kinetic_energy() const { return kinetic_; }

  private:
    [[nodiscard]] bool projects_nodes_() const final { return coupling_ == SolidCoupling::MassProjection; }
    void check_timestep_(const units::UnitSystem& units) const;
    void remember_box_(const Box& box);
    /// Whether the cell changed since the last call.
    bool box_moved_(const Box& box);
    /// Map the nodes and their velocities into another box.
    void carry_to_(const Box& box, Frame& frame);
    void compute_forces_(const LaunchContext& ctx);
    void add_momentum_flux_(const LaunchContext& ctx) const;
    void kick_(const LaunchContext& ctx);
    void drift_(Frame& frame) const;

    double density_, dt_ = 0;
    SolidCoupling coupling_;
    std::optional<multiscale::internal::ProjectedTies> projection_;
    bool project_velocity_ = false;
    std::shared_ptr<const fem::Element> element_;
    std::shared_ptr<const fem::WeakForm> weak_form_;

    std::vector<int> axis_;    ///< direction of each unknown of the weak form
    std::vector<double> mass_; ///< of each node
    std::shared_ptr<const fem::SparseMatrix> k_;
    std::vector<double> u_, force_; ///< u and −K u, row `node * unknowns + i`
    double energy_ = 0, kinetic_ = 0;
    Box box_;                       ///< the box the nodes are in
    std::uint64_t revision_ = 0;    ///< `Box::revision` last seen in the frame
    bool stress_requested_ = false; ///< at the last force evaluation
};

} // namespace ATV::cpu
