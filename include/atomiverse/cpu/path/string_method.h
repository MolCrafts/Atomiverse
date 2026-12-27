/// @file cpu/path/string_method.h
/// @brief Simplified string method (E–Ren–Vanden-Eijnden) (CPU).
#pragma once

#include <array>
#include <functional>
#include <vector>

#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cuda::path {
class StringMethod;
}
namespace ATV {
namespace cpu {
namespace path {

/// @brief Simplified string method with fixed endpoints and uniform Cartesian arc spacing.
class StringMethod {
  public:
    /// @brief Interior + endpoints count (≥ 3).
    int n_images = 12;
    /// @brief Maximum steepest-descent step [length/force].
    double step = 0.01;
    /// @brief Outer iterations.
    BigInt max_iter = 200;
    /// @brief Stop when max |F_perp| < f_tol.
    double f_tol = 0.05;

    /// @brief Configure a fixed number of images.
    /// @param n_images Image count (≥ 3).
    /// @param step Maximum steepest-descent step [length/force].
    /// @param max_iter Outer iterations.
    /// @param f_tol Perpendicular force threshold [energy/length].
    explicit StringMethod(int n_images = 12, double step = 0.01,
                          BigInt max_iter = 200, double f_tol = 0.05);

    /// @brief Write physical energy and all three force columns only.
    using ForceFn = std::function<void(cpu::Frame&)>;
    /// @brief Select a physical evaluator.
    /// @param fn Energy and force callback in consistent units.
    void set_force_fn(ForceFn fn);
    /// @brief Select the dimensionless one-particle Müller–Brown potential.
    void use_muller_brown();
    /// @brief Select the sum of dimensionless (x²−1)² + (y²+z²)/2 wells.
    /// @param coupling Nonnegative spring constant between adjacent rows (model units).
    void use_double_well(double coupling = 0);
    /// @brief Copy the perpendicular force used for the last update.
    /// @param i Interior image index, starting at one.
    /// @return Atom-major xyz components [energy/length] before redistribution.
    std::vector<double> projected_force(int i) const;
    /// @brief Interpolate, evolve and reevaluate the redistributed images.
    /// @param start First endpoint and image template.
    /// @param end Last endpoint with corresponding Cartesian rows.
    /// @return Completed updates, at most max_iter.
    BigInt run(const cpu::Frame& start, const cpu::Frame& end);

    /// @brief Inspect the final maximum.
    /// @return Maximum physical energy in evaluator units.
    double max_energy() const;
    /// @brief Inspect one final energy.
    /// @param i Zero-based index.
    /// @return Physical energy in evaluator units.
    double energy(int i) const;
    /// @brief Copy a final image with physical forces.
    /// @param i Zero-based index.
    /// @param out Destination Frame.
    void image(int i, cpu::Frame& out) const;
    /// @brief Inspect the last update.
    /// @return Whether its maximum perpendicular force fell below f_tol.
    bool converged() const { return ready_ && converged_; }

  private:
    /// @cond
    friend class ATV::cuda::path::StringMethod;
    /// @endcond
    void validate_endpoints_(const cpu::Frame&, const cpu::Frame&);
    void validate_() const;
    void evaluate_();
    void reparameterize_();
    void evolve_once_();

    ForceFn force_;
    double coupling_ = 0;
    bool double_well_ = false;
    std::vector<cpu::Frame> images_;
    std::vector<std::array<const StorageReal*, 3>> positions_;
    std::vector<std::vector<StorageReal>> evolved_;
    std::vector<double> arc_;
    std::vector<std::vector<double>> projections_;
    bool ready_ = false;
    bool converged_ = false;
};

} // namespace path
} // namespace cpu
} // namespace ATV
