/// @file cpu/path/dimer.h
/// @brief Henkelman–Jónsson dimer method (CPU).
#pragma once

#include <cstdint>
#include <memory>
#include <span>

#include "atomiverse/cpu/path/internal/static_forces.h"

namespace ATV::cpu::path
{

/// @brief Dimer saddle search over one Frame (midpoint = saddle estimate).
/// Mount the forces with `set_evaluator` and any neighbor list with
/// `set_neighbor`. The search ends when its saddle criterion (negative
/// curvature and both force tolerances at the midpoint) and every criterion
/// added with `add_criterion` agree. Rotations and translations exclude the union
/// of `atoms.fixed` and tag-keyed `fixed_axes` on a fixed cell and one rank.
class Dimer : private internal::StaticForces
{
  public:
    /// @brief Configure rotation and translation limits.
    /// @param delta Half-separation δ [run length] (> 0).
    /// @param dR Translation step [run length] (> 0).
    /// @param max_rotations Rotation iterations per translation (≥ 1).
    /// @param rot_tol Rotation force tolerance [run force].
    /// @param f_tol Modified-force convergence [run force].
    /// @param seed Initial mode RNG seed.
    explicit Dimer(double delta = 0.01, double dR = 0.05, int max_rotations = 8, double rot_tol = 1e-3,
                   double f_tol = 0.05, std::uint64_t seed = 1);

    /// @brief Choose when the search ends.
    /// @param f_tol Reflected free-force norm threshold [run force] (> 0).
    /// @param rot_tol Rotational norm threshold |(F1 − F2)_⊥| [run force] (> 0). A rotation stops there.
    /// @throws std::invalid_argument when a value is out of range.
    void set_convergence(double f_tol, double rot_tol = 1e-3);

    /// @return Half-separation δ [run length] (dimer length = 2δ).
    [[nodiscard]] double delta() const { return delta_; }
    /// @return Largest translation along the modified force [run length].
    [[nodiscard]] double dR() const { return dR_; }
    /// @return Rotations per translation.
    [[nodiscard]] int max_rotations() const { return max_rotations_; }
    /// @return Rotational force tolerance [run force].
    [[nodiscard]] double rot_tol() const { return rot_tol_; }
    /// @return Reflected force tolerance [run force].
    [[nodiscard]] double f_tol() const { return f_tol_; }
    /// @return Seed of the initial mode.
    [[nodiscard]] std::uint64_t seed() const { return seed_; }

    using StaticForces::add_criterion;
    using StaticForces::converged;
    using StaticForces::set_evaluator;
    using StaticForces::set_evaluator_ref;
    using StaticForces::set_neighbor;
    using StaticForces::set_neighbor_ref;
    using StaticForces::set_units;
    using StaticForces::stop_reason;

    /// @brief Search for a saddle, retaining the mode between translations.
    /// @param frame Midpoint with physical forces (including reactions) and energy in run units on return.
    /// @param max_iter Positive iteration budget including the accepting midpoint.
    /// @return Number of search iterations performed.
    BigInt run(cpu::Frame& frame, BigInt max_iter);
    /// @return Euclidean norm of the reflected free midpoint force [run force].
    double max_force() const;

  private:
    struct Sample;
    class Saddle;
    void end_force_difference_(const cpu::Frame& mid, cpu::Frame& end, std::span<const std::size_t> axes,
                               std::span<const double> mode, std::span<double> difference);

    double delta_;
    double dR_;
    int max_rotations_;
    double rot_tol_;
    double f_tol_;
    std::uint64_t seed_;

    std::shared_ptr<Sample> sample_; ///< Shared with the saddle criterion.
};

} // namespace ATV::cpu::path
