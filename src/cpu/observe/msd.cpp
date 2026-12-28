/// @file cpu/observe/msd.cpp
/// @brief CPU async MSD observer — streams each snapshot into the molpy
/// MSD accumulator (bounded memory; all analysis math in molpy).

#include "atomiverse/cpu/observe/msd.h"

#include <cstddef>
#include <exception>
#include <limits>
#include <stdexcept>

#include "atomiverse/core/log.h"

namespace ATV {

namespace {
/// Spatial dimensionality of the Einstein relation D = slope / (2·dims).
constexpr int kDims = 3;
/// Einstein fit window, fractions of the last lag: skips the ballistic
/// short-time head and the poorly averaged long-lag tail.
constexpr double kFitStart = 0.2;
constexpr double kFitEnd = 0.8;

double require_positive_dt(double dt) {
    if (!(dt > 0.0))
        throw std::invalid_argument(
            "MSD: dt (time between captured frames, fs) must be > 0");
    return dt;
}
} // namespace

MSD::MSD(double dt, int freq, int window)
    : dt_(require_positive_dt(dt)), freq_(freq), window_(window),
      acc_(cpu::compute::MSD{window}.accumulator()),
      d_(std::numeric_limits<double>::quiet_NaN()) {}

void MSD::on_snapshot(const cpu::FrameSnapshot& snap) {
    if (invalid_input_)
        return;
    const int n = snap.n_owned;
    if (n <= 0)
        return;
    if (!gate_.admit(n)) // constant atom count required (single-rank MVP)
        return;

    // Snapshot position fields are double (widened from StorageReal at capture).

    // Worker thread: a molpy refusal (wrapped step, bad frame) is tallied for
    // finalize(), not a reason to stop the run.
    try {
        input_.pack(scratch_, snap.tag, snap.x, snap.y, snap.z, n, snap.step,
                    freq_ > 0 ? freq_ : 1);
        acc_.push(scratch_, dt_, cpu::cell_matrix(snap.box));
        ++n_frames_;
    } catch (const std::exception& e) {
        rejected_.record(e);
        invalid_input_ = true;
    }
}

void MSD::finalize() {
    if (invalid_input_) {
        ATV_WARN("[msd] invalid trajectory input: {}; no result",
                 rejected_.first_reason());
        return;
    }
    if (gate_.rejected() > 0)
        ATV_WARN("[msd] rejected {} snapshot(s) with a changed atom count "
                 "(constant count required)",
                 gate_.rejected());
    if (rejected_.count() > 0)
        ATV_WARN("[msd] molpy refused {} snapshot(s); first: {}",
                 rejected_.count(), rejected_.first_reason());
    if (n_frames_ <= window_) {
        ATV_WARN("[msd] {} frame(s) accumulated; lags 0..{} need at least {} "
                 "— lower `window` or capture more frames. No result",
                 n_frames_, window_, window_ + 1);
        return;
    }

    // finalize() runs from the Runtime's shutdown (a destructor path), so a
    // molpy error is reported, not thrown.
    try {
        const cpu::compute::TimeCorrelation curve = acc_.finish();
        // Einstein D: molpy fits the curve; the relation D = slope / (2·dims)
        // is the composition molpy' Msd documents for the caller.
        const cpu::compute::LinearFitResult fit =
            cpu::compute::LinearFit{kFitStart, kFitEnd}.compute(curve);
        msd_curve_ = curve.values();
        lag_times_ = curve.lag_times();
        d_ = fit.slope / (2.0 * kDims);
    } catch (const std::exception& e) {
        ATV_WARN("[msd] no result: {}", e.what());
    }
}

} // namespace ATV
