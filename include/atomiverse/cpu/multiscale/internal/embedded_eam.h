/// @file cpu/multiscale/internal/embedded_eam.h
/// @brief Coupled nodal and atomic forces for a nonperiodic cluster.
#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "atomiverse/cpu/multiscale/internal/brick_embedding.h"
#include "atomiverse/cpu/multiscale/internal/eam_difference.h"

namespace ATV::cpu::multiscale::internal
{

/// @brief Evaluate a projected quadratic energy and its negative gradient on the full grid.
/// Rigid modes and indefinite matrices are allowed. This operation does not check step stability.
/// @param stiffness Symmetric row-major matrix in nodal xyz order [eV/Angstrom²].
/// @param displacement One displacement per grid node [Angstrom], for 1 to 256 nodes.
/// @param held Number of leading nodes held at zero displacement.
/// @param forces All nodal forces [eV/Angstrom], including the loads balanced by the supports.
/// Overwritten only on success. May overlap displacement.
/// @return Half the displacement contracted with the unrounded stiffness action [eV].
/// @throws std::invalid_argument For inconsistent inputs or unrepresentable results.
[[nodiscard]] double projected_response(std::span<const double> stiffness, std::span<const Vec3> displacement,
                                        std::size_t held, std::span<Vec3> forces);

/// Initial state in grid order, including zero displacement and velocity at held nodes.
struct EmbeddedProjection
{
    std::vector<Vec3> displacement, velocity;
    RemapEnergy energy;
};

/// Thermal state immediately after elastic projection.
struct ProjectedHeat
{
    double heat;        ///< Initial heat of all nodes [eV].
    double temperature; ///< Uniform nodal temperature [K].
};

/// @brief Convert the energy left by an objective elastic projection to heat.
/// The rounded heat must exceed both 1e-9 eV and 128 double epsilons times the sum
/// of the absolute energy terms. The caller must check the stiffness and step separately.
/// @param projection Simultaneous fitted fields and energy terms from EmbeddedEAM::project (1 to 256 nodes).
/// @param elastic Energy from projected_response with the same displacements and slow stiffness [eV].
/// @param capacities Positive heat capacity of every node, including supports [eV/K].
/// @return The remaining heat after deducting the geometric and slow energies once, and its temperature.
/// @throws std::invalid_argument For inconsistent fields, an unresolved heat balance or invalid temperature.
[[nodiscard]] ProjectedHeat projected_heat(const EmbeddedProjection& projection, double elastic,
                                           std::span<const double> capacities);

/// @brief Apply the displacement map and its transpose to the same cluster potential.
/// The lower cluster is reconstructed from the solid. The upper atoms move independently.
/// This term excludes the solid's own strain energy and internal forces.
class EmbeddedEAM
{
  public:
    /// @param embedding Fixed lower reference positions [Angstrom] and their trilinear map.
    /// @param potential Single-element analytic potential for both clusters.
    /// @param upper_count Number of explicit atoms.
    /// @param cutoff Interaction radius [Angstrom].
    /// @param width Switching interval [Angstrom], zero for a hard cutoff.
    /// @param capacity Maximum number of interacting pairs in the combined cluster.
    /// @param rule Keep the reference preload fixed or include its geometric stiffness.
    EmbeddedEAM(BrickEmbedding embedding, EAMPotential potential, int upper_count, double cutoff, double width,
                int capacity, Preload rule = Preload::Linear);

    /// @brief Project the slow reference stiffness onto all nodes, including support reactions.
    /// The returned matrix can have rigid modes. Check the free block separately before use.
    /// @param grid Original grid in x-fastest order [Angstrom], at most 256 nodes.
    /// @return Row-major matrix in interleaved nodal xyz order [eV/Angstrom²].
    /// @throws std::invalid_argument For a mismatched grid or an invalid projected stiffness.
    [[nodiscard]] std::vector<double> slow_stiffness(std::span<const Vec3> grid) const;

    /// @brief Fit a simultaneous snapshot and account for the change of representation.
    /// @param nodes Reference grid nodes in x-fastest order [Angstrom].
    /// @param free_mass Lumped masses of the free suffix of the grid [eV fs²/Angstrom²].
    /// @param atom_mass Common atomic mass [eV fs²/Angstrom²].
    /// @param original Lower positions in site order [Angstrom].
    /// @param velocities Simultaneous lower velocities in the same order [Angstrom/fs].
    /// @param upper Unchanged upper positions [Angstrom].
    /// @return Nodal displacements [Angstrom], velocities [Angstrom/fs] and energy terms [eV].
    /// @throws std::invalid_argument For inconsistent fields, unresolved fits or invalid energies.
    [[nodiscard]] EmbeddedProjection project(std::span<const Vec3> nodes, std::span<const double> free_mass,
                                             double atom_mass, std::span<const Vec3> original,
                                             std::span<const Vec3> velocities, std::span<const Vec3> upper);

    /// @brief Evaluate the preloaded energy difference and its negative gradient.
    /// Include held nodes in both nodal arrays. The support balances their returned force.
    /// Only the linear preload can exert a spurious moment after a finite rotation.
    /// @param displacement Total nodal displacements in grid order [Angstrom].
    /// @param upper Current positions in explicit atom order [Angstrom].
    /// @param node_forces Forces on the solid nodes [eV/Angstrom].
    /// @param atom_forces Forces on the explicit atoms [eV/Angstrom].
    /// @return Combined potential minus lower potential and reference work, plus any quadratic preload [eV].
    /// @throws std::invalid_argument For invalid inputs, overlapping outputs or unresolved forces.
    /// Both outputs change only on success. They may alias inputs.
    [[nodiscard]] double evaluate(std::span<const Vec3> displacement, std::span<const Vec3> upper,
                                  std::span<Vec3> node_forces, std::span<Vec3> atom_forces);

  private:
    BrickEmbedding embedding_;
    EAMDifference difference_;
    std::vector<Vec3> lower_, forces_;
};

} // namespace ATV::cpu::multiscale::internal
