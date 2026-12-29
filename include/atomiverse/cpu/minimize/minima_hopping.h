#pragma once
#include "atomiverse/cpu/minimize/basin_hopping.h"
#include "atomiverse/cpu/minimize/internal/hopping_policy.h"

namespace ATV::cpu::minimizer
{
/// @brief Single-rank Goedecker search for isolated classical systems.
// NOLINTNEXTLINE(bugprone-exception-escape): moving a driver that is bound to a Runtime has to throw.
class MinimaHopping final : private Driver<ATV::sampling::Phase>
{
  public:
    /// @brief Configure NVE escapes and adaptive downward preference.
    /// @param local Borrowed fixed-cell minimizer, must outlive the search.
    /// @param timestep Verlet step in run time units.
    /// @param escape_energy Initial total kinetic energy in run units.
    /// @param threshold Initial strict uphill limit in run energy units.
    /// @param mdmin Number of confirmed valleys per escape.
    /// @param max_md_steps Escape step budget.
    /// @param max_iter Iteration budget per quench.
    /// @param seed Gaussian launch seed reset per run.
    /// @param beta1 K multiplier for a return.
    /// @param beta2 K multiplier for an earlier visit.
    /// @param beta3 K multiplier for a discovery.
    /// @param alpha1 Threshold multiplier on acceptance.
    /// @param alpha2 Threshold multiplier on rejection.
    /// @param energy_tol Absolute energy filter in run units.
    /// @param distance_tol Maximum aligned displacement in run length units.
    MinimaHopping(Minimize& local, double timestep, double escape_energy, double threshold, BigInt mdmin = 1,
                  BigInt max_md_steps = 10000, BigInt max_iter = 500, std::uint64_t seed = 0, double beta1 = 1.1,
                  double beta2 = 1.1, double beta3 = 1 / 1.1, double alpha1 = .98, double alpha2 = 1 / .98,
                  double energy_tol = 1e-8, double distance_tol = 1e-5);
    /// @brief Quench and search, returning the best accepted structure.
    /// @param frame System replaced only after success.
    /// @param attempts Number of escapes.
    /// @param directions Optional velocity Frames in the same tag order.
    /// @return Accepted escapes excluding the initial quench.
    BigInt run(Frame& frame, BigInt attempts, std::span<const Frame> directions = {});
    /// @brief Search state. @return Last accepted energy in run units.
    double current_energy() const { return policy_.current; }
    /// @brief Search state. @return Lowest accepted energy in run units.
    double best_energy() const { return policy_.best; }
    /// @brief Search state. @return Last quench energy in run units or NaN without a quench.
    double last_trial_energy() const { return policy_.trial; }
    /// @brief Search state. @return Kinetic energy for the next launch in run units.
    double escape_energy() const { return policy_.k; }
    /// @brief Search state. @return Strict uphill limit for the next discovery in run units.
    double threshold() const { return policy_.d; }
    /// @brief Search state. @return Number of attempted escapes.
    BigInt attempts() const { return policy_.attempts; }
    /// @brief Search state. @return Number of accepted escapes.
    BigInt accepted() const { return policy_.accepted; }
    /// @brief Search state. @return Last decision or initial before the first escape.
    const char* outcome() const { return policy_.result; }

    /// @brief Last NVE segment. @return Steps including the confirming rise.
    BigInt last_md_steps() const { return last_steps_; }

  private:
    BigInt last_steps_ = 0;
    void validate_components() const override;
    BigInt escape(Frame& trial, const Context& context, Criterion& stop);
    Minimize& local_;
    double dt_;
    BigInt count_, steps_, iterations_;
    std::uint64_t seed_;
    internal::HoppingPolicy& policy_;
};
} // namespace ATV::cpu::minimizer
