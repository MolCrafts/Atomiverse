#pragma once

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/path/internal/static_forces.h"
#include <limits>
#include <string_view>

namespace ATV::cpu::path
{

/// @brief Local minimum-energy crossing search for two smooth surfaces.
/// Mount the evaluators and any neighbor list of each surface on `surface_a()`
/// and `surface_b()`. The optional int32 atoms.fixed mask freezes whole atoms.
/// The fixed_axes block freezes individual coordinates by tag.
class MECP
{
  public:
    /// @brief Construct a regular equality-constrained search.
    /// @param gap_tol Absolute energy gap tolerance (energy).
    /// @param force_tol Mobile projected force norm tolerance (energy/length).
    /// @param max_step Bound on the full displacement norm (length).
    /// @param memory Positive number of L-BFGS curvature pairs.
    /// @param max_backtracks Maximum halvings per search direction.
    explicit MECP(double gap_tol = 1e-9, double force_tol = 1e-7, double max_step = .2, int memory = 8,
                  int max_backtracks = 31);

    /// @brief Evaluator and neighbor slots of surface A.
    /// @return Slots, open until a run and again after it.
    Evaluate& surface_a() { return a_; }
    /// @brief Evaluator and neighbor slots of surface B.
    /// @return Slots, open until a run and again after it.
    Evaluate& surface_b() { return b_; }
    /// @brief Choose the unit style of both surfaces.
    /// @param style Style of the Frame handed to `run`.
    void set_units(std::string_view style);

    /// @brief Search from the supplied geometry, including a final residual check.
    /// @param frame Receives accepted positions, mean energy and mean physical forces.
    /// @param max_iter Nonnegative update budget (zero evaluates only).
    /// @return Accepted update count.
    BigInt run(Frame& frame, BigInt max_iter);

    /// @brief Check both residuals.
    /// @return Whether the last search converged.
    [[nodiscard]] bool converged() const { return reason_ == "converged"; }
    /// @brief Inspect termination.
    /// @return converged, max_iter, singular, line_search_failed, trial_error or not_run.
    [[nodiscard]] std::string_view stop_reason() const { return reason_; }
    /// @brief Inspect backtracking.
    /// @return Count of discarded trial geometries.
    [[nodiscard]] BigInt rejected_trials() const { return rejected_; }
    /// @brief Read surface A.
    /// @return Final A energy in Frame units.
    [[nodiscard]] double energy_a() const { return ea_; }
    /// @brief Read surface B.
    /// @return Final B energy in Frame units.
    [[nodiscard]] double energy_b() const { return eb_; }
    /// @brief Read the signed constraint residual.
    /// @return Energy A minus energy B in Frame units.
    [[nodiscard]] double gap() const { return ea_ - eb_; }
    /// @brief Read the stationarity residual.
    /// @return Mobile projected force norm in Frame units, NaN if undefined.
    [[nodiscard]] double projected_force_norm() const { return norm_; }

  private:
    static constexpr double missing = std::numeric_limits<double>::quiet_NaN();
    double gap_tol_, force_tol_, max_step_;
    int memory_, max_backtracks_;
    BigInt rejected_ = 0;
    internal::StaticForces a_, b_;
    std::string_view reason_ = "not_run";
    double ea_ = missing, eb_ = missing, norm_ = missing;
};
} // namespace ATV::cpu::path
