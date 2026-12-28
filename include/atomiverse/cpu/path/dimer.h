/// @file cpu/path/dimer.h
/// @brief Henkelman–Jónsson dimer method (CPU).
#pragma once

#include <cstdint>
#include <memory>
#include <span>

#include "atomiverse/cpu/path/internal/static_forces.h"

namespace ATV {
namespace cpu {
namespace path {

/// @brief Dimer saddle search over one Frame (midpoint = saddle estimate).
/// Mount the forces with `set_evaluator` and any neighbor list with
/// `set_neighbor`. The search ends when its saddle criterion (negative
/// curvature and both force tolerances at the midpoint) and every criterion
/// added with `add_criterion` agree.
class Dimer : private internal::StaticForces {
  public:
    /// @brief Half-separation δ [Å] (dimer length = 2δ).
    double delta = 0.01;
    /// @brief Translation step [Å] along modified force.
    double dR = 0.05;
    /// @brief Rotation iterations per translation step.
    int max_rotations = 8;
    /// @brief Stop rotating when the rotational force |(F1 − F2)_⊥| <
    ///        rot_tol [eV/Å].
    double rot_tol = 1e-3;
    /// @brief Require |F_mod| < f_tol [eV/Å].
    double f_tol = 0.05;
    /// @brief RNG seed for initial mode N.
    std::uint64_t seed = 1;

    /// @brief Configure rotation and translation limits.
    /// @param delta Half-separation δ [Å] (> 0).
    /// @param dR Translation step [Å] (> 0).
    /// @param max_rotations Rotation iterations per translation (≥ 1).
    /// @param rot_tol Rotation force tolerance [eV/Å].
    /// @param f_tol Modified-force convergence [eV/Å].
    /// @param seed Initial mode RNG seed.
    explicit Dimer(double delta = 0.01, double dR = 0.05, int max_rotations = 8,
                   double rot_tol = 1e-3, double f_tol = 0.05,
                   std::uint64_t seed = 1);

    using StaticForces::add_criterion;
    using StaticForces::converged;
    using StaticForces::set_evaluator;
    using StaticForces::set_evaluator_ref;
    using StaticForces::set_neighbor;
    using StaticForces::set_neighbor_ref;
    using StaticForces::set_units;
    using StaticForces::stop_reason;

    /// @brief Search for a saddle, retaining the mode between translations.
    /// @param frame Midpoint with physical forces and energy on return.
    /// @param max_iter Maximum number of translations.
    /// @return Number of search iterations performed.
    int run(cpu::Frame& frame, int max_iter);
    /// @return Norm of the reflected midpoint force [eV/Å].
    double max_force() const;

  private:
    struct Sample;
    class Saddle;
    void end_force_difference_(const cpu::Frame& mid, cpu::Frame& end,
                               std::span<const double> mode,
                               std::span<double> difference);

    std::shared_ptr<Sample> sample_; ///< Shared with the saddle criterion.
};

} // namespace path
} // namespace cpu
} // namespace ATV
