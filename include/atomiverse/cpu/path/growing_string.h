/// @file cpu/path/growing_string.h
#pragma once

#include "atomiverse/cpu/path/internal/static_forces.h"
#include "atomiverse/cpu/path/internal/string_band.h"

namespace ATV::cpu::path
{

/// @brief Double-ended Cartesian string with fixed endpoints and a variable image count.
class GrowingString : private internal::StaticForces
{
  public:
    /// @brief Set the insertion distance and relaxation controls.
    /// @param spacing Positive mobile Cartesian growth distance [length].
    /// @param step Maximum steepest-descent step [length/force].
    /// @param max_iter Combined budget of paired growth and joined sweeps.
    /// @param f_tol Strict normal force threshold [energy/length], zero disables convergence.
    explicit GrowingString(double spacing, double step = 0.01, BigInt max_iter = 200, double f_tol = 0.05);

    using StaticForces::set_evaluator;
    using StaticForces::set_evaluator_ref;
    using StaticForces::set_neighbor;
    using StaticForces::set_neighbor_ref;
    using StaticForces::set_units;

    /// @return Growth distance [length].
    [[nodiscard]] double spacing() const { return spacing_; }
    /// @return Maximum step [length/force].
    [[nodiscard]] double step() const { return step_; }
    /// @return Combined sweep budget.
    [[nodiscard]] BigInt max_iter() const { return max_iter_; }
    /// @return Convergence threshold [energy/length].
    [[nodiscard]] double f_tol() const { return f_tol_; }

    /// @brief Grow from both ends and relax the joined string at equal arc intervals.
    /// @param start Initial Frame and topology template.
    /// @param end Final Frame in matching row order with identical fixed rows.
    /// @return Completed sweeps, including the first joined force check.
    BigInt run(const Frame& start, const Frame& end);
    /// @brief Discard all results before importing another pair of endpoints.
    void clear_results();
    /// @return Whether the two fronts have joined through a midpoint.
    [[nodiscard]] bool joined() const { return joined_; }
    /// @return Whether every joined interior satisfies the force criterion.
    [[nodiscard]] bool converged() const { return joined_ && StaticForces::converged(); }
    /// @return Number of evaluated images including endpoints, zero before a successful run.
    [[nodiscard]] int n_images() const { return static_cast<int>(images_.size()); }
    /// @brief Copy an evaluated image, including physical forces.
    /// @param i Zero-based index in path order.
    /// @param out Destination Frame.
    void image(int i, Frame& out) const;
    /// @brief Inspect a physical energy.
    /// @param i Zero-based image index.
    /// @return Energy in run units.
    double energy(int i) const;
    /// @return Highest sampled energy in run units, including endpoints.
    double max_energy() const;
    /// @brief Copy a final normal force with zeros for locked atoms.
    /// @param i Joined interior image index, starting at one.
    /// @return Atom-major xyz components [energy/length].
    std::vector<double> projected_force(int i) const;

  private:
    void install_defaults() override;
    double spacing_;
    double step_;
    BigInt max_iter_;
    double f_tol_;
    internal::StringBand band_;
    std::vector<Frame> images_;
    bool joined_ = false;
};

} // namespace ATV::cpu::path
