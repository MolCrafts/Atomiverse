/// @file cpu/bias/abf.h
/// @brief Adaptive biasing force along a tagged distance.
#pragma once

#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/bias/distance_cv.h"
#include "atomiverse/cpu/component/bias.h"

namespace ATV::cpu::bias
{
/// @brief Estimate the radial mean force of an unconstrained pair in three dimensions.
///
/// Register once in top-level Verlet MD at post_force order 50, after conservative forces.
/// Keep the window inside the minimum-image cell's inscribed sphere throughout the run.
/// The shell term assumes a complete sphere even when periodic boundaries clip it.
/// The correction contributes to the virial and leaves the potential energy unchanged.
class ABF final : public cpu::Bias
{
  public:
    /// @brief Start a uniform histogram on [lower, upper).
    /// @param cv Minimum-image distance between two distinct tags.
    /// @param lower Inclusive nonnegative bound in run length units.
    /// @param upper Exclusive upper bound in run length units.
    /// @param bins Positive number of bins.
    /// @param temperature Positive temperature in run units.
    /// @param full_samples Samples per bin for full feedback (at least one).
    ABF(DistanceCV cv, double lower, double upper, int bins, double temperature, BigInt full_samples);

    /// @brief Identify this bias.
    /// @return Diagnostic name.
    [[nodiscard]] std::string name() const override { return "abf"; }
    /// @brief Schedule feedback before external drives and thermostats.
    /// @return MD post-force binding.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::post_force, 50)};
    }
    /// @brief Report whether this estimator defines a potential.
    /// @return False for history-dependent force feedback.
    [[nodiscard]] bool provides_energy() const override { return false; }
    /// @brief Resolve the tags and clear the histogram for a new trajectory.
    /// @param ctx Initial Frame and run units.
    void build(const BuildContext& ctx) override;
    /// @brief Apply frozen history to initial or refreshed forces.
    /// @param ctx Setup force request.
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    /// @brief Sample production forces and apply the ramped correction.
    /// @param ctx Current Frame and force and virial requests.
    void launch(const LaunchContext& ctx) override;
    /// @brief Release the trajectory while keeping the results readable.
    /// @param ctx Ending trajectory.
    void destroy(const DestroyContext& ctx) override;

    /// @brief Read the configured coordinate.
    /// @return A copy of the tagged distance with independent row caches.
    [[nodiscard]] DistanceCV cv() const noexcept { return cv_; }
    /// @brief Read the start of the sampling window.
    /// @return Inclusive lower bound in run length units.
    [[nodiscard]] double lower() const noexcept { return lower_; }
    /// @brief Read the end of the sampling window.
    /// @return Exclusive upper bound in run length units.
    [[nodiscard]] double upper() const noexcept { return upper_; }
    /// @brief Read the histogram resolution.
    /// @return Number of uniform bins.
    [[nodiscard]] int bins() const noexcept { return bins_; }
    /// @brief Read the temperature used for the radial shell term.
    /// @return Temperature in run units.
    [[nodiscard]] double temperature() const noexcept { return temperature_; }
    /// @brief Read the feedback threshold.
    /// @return Samples per bin needed for full feedback.
    [[nodiscard]] BigInt full_samples() const noexcept { return full_samples_; }

    /// @brief Read the histogram.
    /// @return Production sample counts by increasing radius.
    [[nodiscard]] const std::vector<BigInt>& counts() const noexcept { return counts_; }
    /// @brief Read the estimated negative free-energy derivative.
    /// @return Mean forces in run force units, zero in empty bins.
    [[nodiscard]] const std::vector<double>& mean_forces() const noexcept { return means_; }
    /// @brief Read the last separation.
    /// @return Distance in run length units.
    [[nodiscard]] double last_cv() const noexcept { return radius_; }
    /// @brief Read the signed radial correction, positive outwards.
    /// @return Bias in run force units, zero outside the window.
    [[nodiscard]] double last_bias_force() const noexcept { return bias_; }

  private:
    [[nodiscard]] bool requires_md_history() const override { return true; }
    DistanceCV cv_;
    double lower_, upper_, width_ = 0;
    int bins_;
    double temperature_;
    BigInt full_samples_;
    const Context* owner_ = nullptr;
    double twice_kt_ = 0;
    std::vector<BigInt> counts_;
    std::vector<double> means_;
    double radius_ = 0;
    double bias_ = 0;
};
} // namespace ATV::cpu::bias
