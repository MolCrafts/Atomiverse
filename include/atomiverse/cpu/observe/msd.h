/// @file cpu/observe/msd.h
/// @brief CPU async mean-squared-displacement observer (molpy-backed,
/// streaming).
///
/// The C++ engine *measures* (each captured `FrameSnapshot`'s positions and
/// cell are packed into a reusable scratch on the analysis worker thread);
/// molpy *analyzes* (`compute::Msd` over all time origins — the windowed
/// estimator — folded frame-by-frame through its `CorrelatorAccumulator`, then
/// the Einstein slope through `compute::LinearFit`). Memory is
/// O(window · n_atoms) for the lag ring — never O(trajectory). No analysis
/// math and no record type live in C++ — see molpy crates/molrs/src/compute/time_series/.
///
/// Lossless: every step on the cadence reaches the accumulator through the
/// driver's shared capture buffer (`cpu::CaptureBuffer`); a slow analysis
/// makes the run wait, it never skips a frame.
///
/// @see cpu::VACF (observe/vacf.h) for the same streaming async pattern.
#pragma once

#include <string>
#include <vector>

#include "atomiverse/cpu/asynchronous/async_observer.h"
#include "atomiverse/cpu/observe/constant_count_gate.h"
#include "atomiverse/cpu/observe/internal/correlation_clock.h"
#include "atomiverse/cpu/observe/trajectory_metrics.h"

namespace ATV
{

/// @brief MD async mean-squared-displacement observer.
///
/// Streams positions + cell from each captured `FrameSnapshot` into the molpy
/// MSD accumulator; `finalize()` reads the all-origins MSD(t) curve over lags
/// `0..=window`, composes the Einstein D = slope / (2·3) from a molpy
/// `LinearFit` over the 20–80 % lag window. The caller reads both here; the
/// observer writes no file.
///
/// MD captures signed image flags and restores continuous positions with
/// the current cell. A manually supplied snapshot without images must already
/// be unwrapped. A displacement greater than half the cell height between
/// captures stops the run.
///
/// Usage:
/// @code{.cpp}
/// MSD msd{0.1, 100};
/// cpu::md::MD sim;
/// sim.set_integrator(cpu::md::VelocityVerlet{0.001});
/// sim.set_neighbor(cpu::NeighborList<>{6.8});
/// sim.set_evaluator(cpu::PairLJCut{0.0104, 3.4, 6.8});
/// sim.set_observer_ref(msd);
/// sim.build();
/// sim.run(frame, 100000);
/// sim.shutdown();
/// @endcode
class MSD : public cpu::md::AsyncObserver
{
  public:
    /// @param dt         Time between captures [run time units]. MD requires a fixed
    ///                   timestep and checks that dt equals timestep times max(1, freq).
    /// @param freq        sample cadence [steps]: the state after every `freq`-th
    ///              completed step, step 0 included (0 = every step).
    /// @param window      max lag [captured frames] of the curve and the
    ///                    Einstein fit (>= 1); bounds the position ring to
    ///                    O(window · n_atoms) memory. The run must capture at
    ///                    least `window + 1` frames — molpy refuses a lag with
    ///                    no origin rather than clamping it.
    /// @throws std::invalid_argument when `dt` is nonfinite, `dt <= 0` or `window < 1`.
    explicit MSD(double dt, int freq = 0, int window = 256);

    /// @brief This analysis consumes a complete system, not a spatial shard.
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    [[nodiscard]] std::string name() const override { return "msd_async"; }
    [[nodiscard]] int frequency() const override { return clock_.frequency(); }
    /// @brief Validate the capture interval before MD begins.
    /// @return The fixed-step clock for this observer.
    cpu::TimestepConsumer* as_timestep_consumer() override { return &clock_; }

    [[nodiscard]] CaptureColumns capture_columns() const override
    {
        CaptureColumns m;
        m.images = true;
        m.tags = true;
        m.positions = true;
        return m;
    }

    void on_snapshot(const cpu::FrameSnapshot& snap) override;
    void finalize() override;

    /// @brief The MSD(t) curve [Å²] over lags `0..=window` (index 0 = 0).
    /// @throws the reason when there is no result: too few frames, or the driver has yet to finalize the observer.
    [[nodiscard]] const std::vector<double>& curve() const
    {
        outcome_.require();
        return msd_curve_;
    }
    /// @brief Lag times [run time units] of `curve()`; throws as `curve()`.
    [[nodiscard]] const std::vector<double>& lag_times() const
    {
        outcome_.require();
        return lag_times_;
    }
    /// @brief Einstein diffusion coefficient D [Å² / run time unit]; throws as `curve()`.
    [[nodiscard]] double diffusion() const
    {
        outcome_.require();
        return d_;
    }
    [[nodiscard]] int n_frames() const { return n_frames_; }

  private:
    cpu::internal::CorrelationClock clock_;
    int window_;

    cpu::CorrelationInput input_;
    cpu::ConstantCountGate gate_;             ///< every snapshot has the same atoms
    cpu::Outcome outcome_;                    ///< whether the result below exists
    std::vector<double> scratch_;             ///< reused blocked x|y|z packing buffer
    cpu::compute::CorrelatorAccumulator acc_; ///< molpy streaming MSD state
    int n_frames_ = 0;
    std::vector<double> msd_curve_;
    std::vector<double> lag_times_;
    double d_ = 0; ///< Einstein D [Å² / run time unit]
};

} // namespace ATV
