/// @file cpu/observe/vacf.h
/// @brief CPU async velocity-autocorrelation-function observer (molpy-backed,
/// streaming).
///
/// The engine measures (each captured `FrameSnapshot`'s velocities are packed
/// into a reusable scratch); molpy analyzes (`compute::Vacf` through its
/// `CorrelatorAccumulator`: streaming lagged-product sums with the exact
/// mean-subtraction correction, equal to the batch FFT-ACF to round-off).
/// Memory is O(resolution · n_atoms) for the lag ring — never O(trajectory).
/// No analysis math in C++. The VACF is the VDOS / Green-Kubo-diffusion input,
/// complementing the Einstein route in cpu::MSD.
///
/// @see cpu::MSD (observe/msd.h) for the streaming async-observer pattern.
#pragma once

#include <string>
#include <vector>

#include "atomiverse/cpu/asynchronous/async_observer.h"
#include "atomiverse/cpu/observe/constant_count_gate.h"
#include "atomiverse/cpu/observe/internal/correlation_clock.h"
#include "atomiverse/cpu/observe/trajectory_metrics.h"

namespace ATV
{

/// @brief MD async velocity-autocorrelation observer.
///
/// Streams velocities from each captured `FrameSnapshot` into the molpy VACF
/// accumulator; `finalize()` reads the mean-subtracted, unbiased,
/// DOF-averaged VACF(t) over lags `0..=resolution`. It writes no file.
/// Requires a constant atom count across the captured window (single-rank /
/// no migration).
class VACF : public cpu::md::AsyncObserver
{
  public:
    /// @param dt         Time between captures [run time units]. MD requires a fixed
    ///                   timestep and checks that dt equals timestep times max(1, freq).
    /// @param resolution max lag [captured frames] (>= 1); bounds the velocity
    ///                   ring to O(resolution · n_atoms) memory. The run must
    ///                   capture at least `resolution + 1` frames — molpy
    ///                   refuses a lag with no origin rather than clamping it.
    /// @param freq       sample cadence [steps]: the state after every `freq`-th
    ///              completed step, step 0 included (0 = every step).
    /// @throws std::invalid_argument when `dt` is nonfinite, `dt <= 0` or `resolution < 1`.
    explicit VACF(double dt, int resolution = 256, int freq = 0);

    /// @brief This analysis consumes a complete system, not a spatial shard.
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    [[nodiscard]] std::string name() const override { return "vacf_async"; }
    [[nodiscard]] int frequency() const override { return clock_.frequency(); }
    /// @brief Validate the capture interval before MD begins.
    /// @return The fixed-step clock for this observer.
    cpu::TimestepConsumer* as_timestep_consumer() override { return &clock_; }

    [[nodiscard]] CaptureColumns capture_columns() const override
    {
        CaptureColumns m;
        m.tags = true;
        m.velocities = true;
        return m;
    }

    void on_snapshot(const cpu::FrameSnapshot& snap) override;
    void finalize() override;

    /// @brief The VACF(t) curve [(Å / run time unit)²] over lags `0..=resolution`.
    /// @throws the reason when there is no result: too few frames, or the driver has yet to finalize the observer.
    [[nodiscard]] const std::vector<double>& curve() const
    {
        outcome_.require();
        return vacf_curve_;
    }
    /// @brief Lag times [run time units] of `curve()`; throws as `curve()`.
    [[nodiscard]] const std::vector<double>& lag_times() const
    {
        outcome_.require();
        return lag_times_;
    }
    [[nodiscard]] int n_frames() const { return n_frames_; }

  private:
    cpu::internal::CorrelationClock clock_;
    int resolution_;

    cpu::CorrelationInput input_;
    cpu::ConstantCountGate gate_;             ///< every snapshot has the same atoms
    cpu::Outcome outcome_;                    ///< whether the result below exists
    std::vector<double> scratch_;             ///< reused blocked vx|vy|vz buffer
    cpu::compute::CorrelatorAccumulator acc_; ///< molpy streaming VACF state
    int n_frames_ = 0;
    std::vector<double> vacf_curve_;
    std::vector<double> lag_times_;
};

} // namespace ATV
