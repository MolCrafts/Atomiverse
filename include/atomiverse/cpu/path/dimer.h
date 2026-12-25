/// @file cpu/path/dimer.h
/// @brief Henkelman–Jónsson dimer method (CPU).
#pragma once

#include <cstdint>
#include <functional>
#include <span>

#include "atomiverse/cpu/frame/frame.h"

namespace ATV {
namespace cpu {
namespace path {

/// @brief Dimer saddle search over one Frame (midpoint = saddle estimate).
/// Requires negative curvature and both force tolerances at the midpoint.
class Dimer {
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

    /// @brief Evaluate physical forces and energy at the supplied positions.
    using ForceFn = std::function<void(cpu::Frame&)>;
    /// @brief Select a midpoint and endpoint evaluator.
    /// @param fn Writes forces [eV/Å] and energy [eV] without moving atoms.
    void set_force_fn(ForceFn fn);
    /// @brief Use the analytic planar saddle with initial mode along y.
    /// @param kx Stable spring constant [eV/Å²].
    /// @param ky Magnitude of unstable spring constant [eV/Å²].
    void use_inverted_harmonic(double kx = 1.0, double ky = 1.0);
    /// @brief Search for a saddle, retaining the mode between translations.
    /// @param frame Midpoint with physical forces and energy on return.
    /// @param max_iter Maximum number of translations.
    /// @return Number of search iterations performed.
    int run(cpu::Frame& frame, int max_iter);
    /// @return Whether the search met all three saddle conditions.
    bool converged() const { return converged_; }
    /// @return Norm of the reflected midpoint force [eV/Å].
    double max_force() const { return f_mod_; }

  private:
    void eval_force_(cpu::Frame& f, std::span<const TagInt> tags);
    void validate_() const;
    void end_force_difference_(const cpu::Frame& mid, cpu::Frame& end,
                               std::span<const double> mode,
                               std::span<double> difference);

    ForceFn force_fn_;
    bool use_test_pot_ = false;
    double kx_ = 1.0, ky_ = 1.0;
    double f_mod_ = 0;
    bool converged_ = false;
};

} // namespace path
} // namespace cpu
} // namespace ATV
