/// @file cpu/path/string_method.h
/// @brief Simplified string method (E–Ren–Vanden-Eijnden) (CPU).
#pragma once

#include <array>
#include <vector>

#include "atomiverse/cpu/path/internal/static_forces.h"

namespace ATV {
namespace cpu {
namespace path {

/// @brief Simplified string method with fixed endpoints and uniform Cartesian arc spacing.
///
/// Mount the forces with `set_evaluator` and any neighbor list with
/// `set_neighbor`. The band has converged once the perpendicular force of every
/// image fell below f_tol (`AllReplicasConverged`), unless `add_criterion`
/// supplies another requirement.
class StringMethod : private internal::StaticForces {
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

    using StaticForces::add_criterion;
    using StaticForces::set_evaluator;
    using StaticForces::set_evaluator_ref;
    using StaticForces::set_neighbor;
    using StaticForces::set_neighbor_ref;
    using StaticForces::set_units;
    using StaticForces::stop_reason;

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
    /// @return Whether the criteria accepted it.
    bool converged() const { return ready_ && StaticForces::converged(); }

  private:
    void install_defaults() override;
    void evaluate_band_();
    void reparameterize_();
    void evolve_once_();

    std::vector<cpu::Frame> images_;
    std::vector<std::array<const StorageReal*, 3>> positions_;
    std::vector<std::vector<StorageReal>> evolved_;
    std::vector<double> arc_;
    std::vector<std::vector<double>> projections_;
    bool ready_ = false;
};

} // namespace path
} // namespace cpu
} // namespace ATV
