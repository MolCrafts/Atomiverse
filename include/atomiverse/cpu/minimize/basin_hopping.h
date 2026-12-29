#pragma once

#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/minimize/internal/basin_acceptance.h"

namespace ATV::cpu::minimizer
{
class Minimize;

namespace internal
{
struct BasinSnapshots
{
    Frame current;
    Frame best{current};

    void promote(Frame&& trial, bool improved);
};
} // namespace internal

/// @brief Fixed-cell, single-rank Metropolis search over local minima.
// NOLINTNEXTLINE(bugprone-exception-escape): moving a driver that is bound to a Runtime has to throw.
class BasinHopping final : private Driver<ATV::sampling::Phase>
{
  public:
    /// @brief Configure uniform Cartesian proposals and independent quenches.
    /// @param local Borrowed minimizer with energy and force sources.
    /// It must outlive this search.
    /// @param temperature Positive temperature in run units (K in metal).
    /// @param displacement Positive per-coordinate half-width in run length units.
    /// @param seed Random stream seed, reset on each run.
    /// @param max_iter Positive iteration budget for each quench.
    BasinHopping(Minimize& local, double temperature, double displacement, std::uint64_t seed, BigInt max_iter);

    /// @brief Quench once, then attempt hops. Failed trial quenches are rejected.
    /// @param frame Input system, replaced with the lowest accepted minimum.
    /// @param hops Number of proposals after the initial quench (nonnegative).
    /// @return Number of accepted proposals.
    BigInt run(Frame& frame, BigInt hops);

    /// @brief Chain endpoint. @return Last accepted energy in run units.
    double current_energy() const { return acceptance_.energy; }
    /// @brief Best minimum. @return Lowest accepted energy in run units.
    double best_energy() const { return acceptance_.lowest; }
    /// @brief Proposal count. @return Attempts excluding the initial quench.
    BigInt attempts() const { return acceptance_.attempts; }
    /// @brief Acceptance count. @return Number of successful proposals.
    BigInt accepted() const { return acceptance_.accepted; }
    /// @brief Last Metropolis weight. @return Zero for no trial or failed quench.
    double last_probability() const { return acceptance_.probability; }
    /// @brief Last decision. @return False without a trial or after rejection.
    bool last_accepted() const { return acceptance_.last_accepted; }

  private:
    void validate_components() const override;
    Minimize& local_;
    double displacement_;
    std::uint64_t seed_;
    BigInt max_iter_;
    internal::BasinAcceptance& acceptance_;
};
} // namespace ATV::cpu::minimizer
