#pragma once
#include "atomiverse/cuda/driver/driver.cuh"

namespace ATV::cuda::path {
/// @brief Resident saddle search. Mount graph-capturable, row-preserving
/// physical forces with set_evaluator and their neighbor list with set_neighbor.
/// Each evaluation is a static force call with no dynamics time advance.
class Dimer : public Driver<ATV::evaluate::Phase> {
  public:
    double delta;       ///< Half-separation [Å].
    double dR;          ///< Maximum translation [Å].
    int max_rotations;  ///< Rotation budget per midpoint.
    double rot_tol;     ///< Rotational force threshold [eV/Å].
    double f_tol;       ///< Reflected force threshold [eV/Å].
    std::uint64_t seed; ///< Initial mode seed.
    /// @brief Configure a search.
    /// @param delta Half-separation [Å].
    /// @param dR Maximum translation [Å].
    /// @param max_rotations Rotation budget per midpoint.
    /// @param rot_tol Rotational force threshold [eV/Å].
    /// @param f_tol Reflected force threshold [eV/Å].
    /// @param seed Initial mode seed.
    explicit Dimer(double delta = .01, double dR = .05, int max_rotations = 8,
                   double rot_tol = .001, double f_tol = .05,
                   std::uint64_t seed = 1);
    /// @brief Select the planar analytic saddle instead of mounting evaluators.
    /// @param kx Stable spring constant [eV/Å²].
    /// @param ky Unstable spring magnitude [eV/Å²].
    void use_inverted_harmonic(double kx = 1, double ky = 1);
    /// @brief Search and return the physical midpoint state.
    /// Extra criteria must supply a device policy without phase bindings.
    /// Check converged() and stop_reason() for the combined verdict.
    /// @param frame Input geometry and output positions, energy, forces and virial.
    /// @param max_iter Translation budget.
    /// @return Number of search iterations.
    BigInt run(cpu::Frame& frame, BigInt max_iter);
    /// @brief Read the last force norm.
    /// @return Reflected force norm [eV/Å].
    double max_force() const { return force_; }

  private:
    void install_defaults() override;
    void validate_components() const override;
    double kx_ = 0, ky_ = 0, force_ = 0;
};
} // namespace ATV::cuda::path
