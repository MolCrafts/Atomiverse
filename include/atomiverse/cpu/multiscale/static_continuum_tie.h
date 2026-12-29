/// @file cpu/multiscale/static_continuum_tie.h
/// @brief Equilibrium of an elastic mesh tied to prescribed atoms.
#pragma once

#include <array>

#include "atomiverse/cpu/finite_element/static_problem.h"

namespace ATV::cpu
{

/// @brief Forces exerted by the supports on the mesh [force].
inline constexpr std::array kNodeReaction{fem::node_column<AccReal>("reaction_x"),
                                          fem::node_column<AccReal>("reaction_y"),
                                          fem::node_column<AccReal>("reaction_z")};

/// @brief Elastic strain energy plus spring energy, before load work [energy].
inline constexpr MetaKey<double> kStoredEnergy{"stored_energy", true};

/// @brief Minimize elastic and tie energy less load work with the atoms fixed.
///
/// Both calls replace the displacements, forces on atoms and nodes, support
/// reactions, kStoredEnergy and kEnergy. A bar has rigid transverse axes.
/// The nearest image chosen on the reference mesh must stay nearest.
class StaticContinuumTie
{
  public:
    /// @param problem Configured axial bar or elastic solid, copied at construction.
    /// @param stiffness Positive spring constant [energy/length²].
    StaticContinuumTie(fem::StaticProblem problem, double stiffness);

    /// @return The static problem used for each equilibrium.
    [[nodiscard]] const fem::StaticProblem& problem() const { return problem_; }
    /// @return The spring constant [energy/length²].
    [[nodiscard]] double stiffness() const { return stiffness_; }

    /// @brief Solve for the equilibrium displacements.
    /// @param frame Local atoms, mesh and reference ties in consistent units.
    /// @return Minimized potential including load work [energy].
    double calc_energy(Frame& frame) const;

    /// @brief Write the negative gradient of the minimized potential [force].
    /// @param frame Local atoms, mesh and reference ties in consistent units.
    void calc_forces(Frame& frame) const;

  private:
    void equilibrate_(Frame& frame) const;

    fem::StaticProblem problem_;
    double stiffness_;
};

} // namespace ATV::cpu
