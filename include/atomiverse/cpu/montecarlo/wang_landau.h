#pragma once

#include <vector>

#include "atomiverse/cpu/driver/outcome_policy.h"

namespace ATV::cpu::mc
{

/// @brief Estimate log densities in equal energy bins for fixed-volume,
/// fixed-population displacements. A completed estimate gives fixed weights.
class WangLandau final : public OutcomePolicy
{
  public:
    /// @brief Configure the energy window and refinement schedule.
    /// @param lower Inclusive minimum in run energy units.
    /// @param upper Exclusive maximum in run energy units.
    /// @param bins Number of reachable energy bins.
    /// @param initial Initial dimensionless log modification factor.
    /// @param terminal Freeze when the log factor reaches or falls below this value.
    /// @param flatness Minimum visit count as a fraction of the mean.
    /// @param interval Trials between histogram checks.
    /// @param min_log_growth Minimum mean increase in log DOS per stage (dimensionless).
    WangLandau(double lower, double upper, int bins, double initial = 1, double terminal = 0x1p-16,
               double flatness = 0.8, BigInt interval = 100, double min_log_growth = 0);

    /// @brief Identify the policy.
    /// @return Diagnostic name.
    [[nodiscard]] const char* name() const override { return "wang_landau"; }
    /// @brief Reset the estimate and locate the initial bin without counting a visit.
    /// @param s Evaluated initial state.
    void on_start(const LoopState& s) override;
    /// @brief Decide a proposal and record the occupied bin during adaptation.
    /// @param s Evaluated trial state.
    /// @return Commit or rollback for the MC transaction.
    Outcome after_stages(const LoopState& s) override;

    /// @brief Inspect the density estimate.
    /// @return Natural log counts up to a common additive constant.
    [[nodiscard]] const std::vector<double>& log_dos() const { return log_dos_; }
    /// @brief Inspect the current refinement stage.
    /// @return Visits per bin since the most recent refinement.
    [[nodiscard]] const std::vector<BigInt>& histogram() const { return histogram_; }
    /// @brief Inspect the update size.
    /// @return Current dimensionless log modification factor.
    [[nodiscard]] double log_factor() const { return gamma_; }
    /// @brief Inspect refinement progress.
    /// @return Number of completed stages.
    [[nodiscard]] int refinements() const { return refinements_; }
    /// @brief Locate the last accepted state.
    /// @return Zero-based bin or -1 before initialization.
    [[nodiscard]] int current_bin() const { return current_; }
    /// @brief Check whether weights are frozen.
    /// @return True after the last refinement.
    [[nodiscard]] bool complete() const { return gamma_ <= terminal_; }

  private:
    [[nodiscard]] int bin_(double energy) const;
    double lower_, upper_, width_, inverse_width_;
    double initial_, terminal_, flatness_, gamma_, min_log_growth_;
    BigInt interval_, visits_ = 0;
    int current_ = -1, refinements_ = 0;
    std::vector<double> log_dos_;
    std::vector<BigInt> histogram_;
};

} // namespace ATV::cpu::mc
