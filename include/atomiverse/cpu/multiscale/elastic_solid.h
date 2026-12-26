/// @file cpu/multiscale/elastic_solid.h
/// @brief cpu::ElasticSolid — a finite-element solid that moves in step with
///        molecular dynamics.
#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "atomiverse/cpu/component/bias.h"
#include "atomiverse/cpu/component/timestep_protocol.h"
#include "atomiverse/cpu/finite_element/element.h"
#include "atomiverse/cpu/finite_element/mesh.h"
#include "atomiverse/cpu/finite_element/sparse_matrix.h"
#include "atomiverse/cpu/finite_element/weak_form.h"

namespace ATV::cpu {

/// Node velocity, in the run's velocity unit.
inline constexpr std::array kNodeVelocity{fem::node_column<AccReal>("vx"),
                                          fem::node_column<AccReal>("vy"),
                                          fem::node_column<AccReal>("vz")};

/// @brief Moves an elastic mesh with the velocity Verlet step of the atoms.
///
/// The nodes carry lumped masses and feel their loads f, the elastic forces and
/// `kNodeTieForce`, which a `ContinuumTie` writes. The energy
/// uᵀ K u / 2 − f · u enters `kEnergy`. The kinetic energy of the solid does
/// not enter `kKinetic`, which measures the temperature of the atoms.
/// Everything is in the units of the run, moduli in energy per volume.
///
/// @code
/// ElasticSolid solid{density};
/// solid.set_element(std::make_shared<fem::LinearTetrahedron>());
/// solid.set_weak_form(std::make_shared<fem::Elasticity>(youngs, poisson));
/// for (auto phase : {md::Phase::initial_integrate, md::Phase::force,
///                    md::Phase::final_integrate})
///     sim.on(phase).add_ref(solid);
/// @endcode
class ElasticSolid : public Bias, public TimestepConsumer {
  public:
    /// @param density Density of the solid [mass/volume], or its mass per length
    ///                for segments; positive.
    /// @throws std::invalid_argument if it is not.
    explicit ElasticSolid(double density);

    /// @param element The shape functions; not null.
    void set_element(std::shared_ptr<const fem::Element> element);
    /// @param weak_form The elastic law; not null. Its unknowns must be
    ///                  displacements.
    void set_weak_form(std::shared_ptr<const fem::WeakForm> weak_form);

    std::string name() const override { return "elastic_solid"; }
    std::vector<DefaultBinding> default_bindings() const override;

    TimestepConsumer* as_timestep_consumer() override { return this; }
    bool timestep_required() const override { return true; }
    void set_timestep(double timestep) override;

    /// @throws std::logic_error if the element, the weak form or the timestep
    ///         is missing.
    /// @throws std::invalid_argument for an unusable mesh, or a timestep at
    ///         which the solid is certain to be unstable.
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

    /// @return Elastic energy less the work of the loads, at the last force
    ///         evaluation [energy].
    double last_energy() const { return energy_; }
    /// @return Kinetic energy of the solid after the last step [energy].
    double last_kinetic_energy() const { return kinetic_; }

  private:
    void check_timestep_(const units::UnitSystem& units) const;
    void compute_forces_(Frame& frame);
    void kick_(const LaunchContext& ctx);
    void drift_(Frame& frame) const;

    double density_, dt_ = 0;
    std::shared_ptr<const fem::Element> element_;
    std::shared_ptr<const fem::WeakForm> weak_form_;

    std::vector<int> axis_;    ///< direction of each unknown of the weak form
    std::vector<double> mass_; ///< of each node
    std::shared_ptr<const fem::SparseMatrix> k_;
    std::vector<double> u_, force_; ///< row `node * unknowns + i`
    double energy_ = 0, kinetic_ = 0;
};

} // namespace ATV::cpu
