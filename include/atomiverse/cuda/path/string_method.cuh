#pragma once
#include "atomiverse/cuda/driver/driver.cuh"

namespace ATV::cuda::path
{
/// @brief Fixed-image Cartesian string that stays on the device.
///
/// Mount graph-capturable, row-preserving forces with `set_evaluator` and their
/// neighbor list with `set_neighbor`. Every image is loaded into the one device
/// Frame in turn and evaluated there, with no dynamics time advance. The band,
/// its projection and its redistribution use FP64. The string ends once the
/// perpendicular force of every image fell below f_tol. Further criteria are
/// refused.
class StringMethod : public Driver<ATV::evaluate::Phase>
{
  public:
    /// @brief Configure a fixed number of images.
    /// @param n_images Image count (≥ 3).
    /// @param step Maximum steepest-descent step [length/force].
    /// @param max_iter Update budget.
    /// @param f_tol Perpendicular force threshold [energy/length].
    explicit StringMethod(int n_images = 12, double step = .01, BigInt max_iter = 200, double f_tol = .05);
    /// @brief Choose when the band has converged.
    /// @param f_tol Largest perpendicular force of an image [energy/length] (≥ 0).
    /// @throws std::invalid_argument when the value is out of range.
    void set_convergence(double f_tol);
    /// @brief Choose the largest number of updates.
    /// @param max_iter Update budget (≥ 1).
    /// @throws std::invalid_argument when the value is out of range.
    void set_max_iter(BigInt max_iter);

    /// @return Images with both end points.
    [[nodiscard]] int n_images() const { return n_images_; }
    /// @return Largest steepest-descent step [length/force].
    [[nodiscard]] double step() const { return step_; }
    /// @return Update budget.
    [[nodiscard]] BigInt max_iter() const { return max_iter_; }
    /// @return Perpendicular force threshold [energy/length].
    [[nodiscard]] double f_tol() const { return f_tol_; }
    /// @brief Relax the complete band.
    /// @param start Fixed first image and template.
    /// @param end Fixed last image in matching atom order and units.
    /// @return Number of completed updates.
    BigInt run(const cpu::Frame& start, const cpu::Frame& end);
    /// @brief Inspect the last update.
    /// @return Whether its maximum perpendicular force fell below f_tol.
    // NOLINTNEXTLINE(bugprone-derived-method-shadowing-base-method): the band also asks whether it has run.
    bool converged() const { return ready_ && Driver::converged(); }
    /// @brief Inspect one final energy.
    /// @param i Zero-based image index.
    /// @return Physical energy in evaluator units.
    double energy(int i) const;
    /// @brief Find the highest final energy.
    /// @return Maximum physical energy in evaluator units.
    double max_energy() const;
    /// @brief Copy one snapshot from the retrieved band.
    /// @param i Zero-based image index.
    /// @param out Destination Frame with physical forces and energy.
    void image(int i, cpu::Frame& out) const;
    /// @brief Read the projection before the last redistribution.
    /// @param i Interior image index starting at one.
    /// @return Atom-major xyz force components in evaluator units.
    std::vector<double> projected_force(int i) const;

  private:
    void install_defaults() override;
    void validate_components() const override;

    int n_images_;
    double step_;
    BigInt max_iter_;
    double f_tol_;

    // Keep the retrieved planes intact. Only image() copies the topology.
    cpu::Frame ends_[2];
    std::vector<double> band_;
    int count_ = 0;
    bool ready_ = false;
};
} // namespace ATV::cuda::path
