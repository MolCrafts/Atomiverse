#pragma once
#include "atomiverse/cuda/driver/driver.cuh"

namespace ATV::cuda::path
{
/// @brief Resident saddle search. Mount graph-capturable, row-preserving
/// physical forces with set_evaluator and their neighbor list with set_neighbor.
/// Each evaluation is a static force call with no dynamics time advance.
class Dimer : public Driver<ATV::evaluate::Phase>
{
  public:
    /// @brief Configure a search.
    /// @param delta Half-separation [Å].
    /// @param dR Maximum translation [Å].
    /// @param max_rotations Rotation budget per midpoint.
    /// @param rot_tol Rotational force threshold [eV/Å].
    /// @param f_tol Reflected force threshold [eV/Å].
    /// @param seed Initial mode seed.
    explicit Dimer(double delta = .01, double dR = .05, int max_rotations = 8, double rot_tol = .001,
                   double f_tol = .05, std::uint64_t seed = 1);
    /// @brief Choose when the search ends.
    /// @param f_tol Largest reflected midpoint force [eV/Å] (> 0).
    /// @param rot_tol Largest rotational force |(F1 − F2)_⊥| [eV/Å] (> 0). A rotation stops there.
    /// @throws std::invalid_argument when a value is out of range.
    void set_convergence(double f_tol, double rot_tol = 1e-3);

    /// @return Half-separation δ [Å] (dimer length = 2δ).
    [[nodiscard]] double delta() const { return delta_; }
    /// @return Largest translation along the modified force [Å].
    [[nodiscard]] double dR() const { return dR_; }
    /// @return Rotations per translation.
    [[nodiscard]] int max_rotations() const { return max_rotations_; }
    /// @return Rotational force tolerance [eV/Å].
    [[nodiscard]] double rot_tol() const { return rot_tol_; }
    /// @return Reflected force tolerance [eV/Å].
    [[nodiscard]] double f_tol() const { return f_tol_; }
    /// @return Seed of the initial mode.
    [[nodiscard]] std::uint64_t seed() const { return seed_; }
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
    double delta_;
    double dR_;
    int max_rotations_;
    double rot_tol_;
    double f_tol_;
    std::uint64_t seed_;
    double kx_ = 0, ky_ = 0, force_ = 0;
};
} // namespace ATV::cuda::path
