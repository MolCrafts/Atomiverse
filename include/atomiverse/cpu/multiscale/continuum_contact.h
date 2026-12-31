/// @file cpu/multiscale/continuum_contact.h
/// @brief Frictionless contact of point atoms with a deforming solid.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "atomiverse/cpu/multiscale/internal/nodal_force.h"

namespace ATV::cpu
{

/// @brief One-sided harmonic contact with a conforming mesh of linear tetrahedra.
///
/// For each interior atom x the nearest exterior point q in the current
/// configuration gives U = k |q - x|² / 2. Equal distances select the
/// lexicographically first sorted face. Touching and exterior atoms are free.
/// The atom receives k (q - x), the three nodes its opposite in barycentric
/// shares. The nodal fx, fy, fz columns hold the sum with any ContinuumTie
/// forces. Coordinates must lie in the same image. Use one rank and one
/// Verlet timestep, with all three nodal displacements present.
class ContinuumContact : public multiscale::internal::NodalForce
{
  public:
    /// @brief Apply the same contact penalty to every atom.
    /// @param stiffness Finite positive k [energy/length²].
    explicit ContinuumContact(double stiffness);
    ~ContinuumContact() override;
    ContinuumContact(ContinuumContact&&) noexcept;
    ContinuumContact& operator=(ContinuumContact&&) noexcept;
    ContinuumContact(const ContinuumContact&) = delete;
    ContinuumContact& operator=(const ContinuumContact&) = delete;

    [[nodiscard]] std::string name() const override { return "continuum_contact"; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override;
    void build(const BuildContext& ctx) override;
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const LaunchContext& ctx) override;

    /// @brief Read the harmonic penalty for penetration.
    /// @return Contact stiffness k [energy/length²].
    [[nodiscard]] double stiffness() const noexcept { return stiffness_; }

    /// @return Contact energy at the last force evaluation [energy].
    [[nodiscard]] double last_energy() const { return energy_; }

  private:
    class Mesh;
    std::unique_ptr<Mesh> mesh_;
    double stiffness_, energy_ = 0;
};

} // namespace ATV::cpu
