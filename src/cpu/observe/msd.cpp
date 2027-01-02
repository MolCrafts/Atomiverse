/// @file cpu/observe/msd.cpp
/// @brief CPU async MSD observer — streams each snapshot into the molpy
/// MSD accumulator (bounded memory; all analysis math in molpy).

#include "atomiverse/cpu/observe/msd.h"

#include <cstddef>
#include <format>
#include <stdexcept>

namespace ATV
{

namespace
{
/// Spatial dimensionality of the Einstein relation D = slope / (2·dims).
constexpr int kDims = 3;
/// Einstein fit window, fractions of the last lag: skips the ballistic
/// short-time head and the poorly averaged long-lag tail.
constexpr double kFitStart = 0.2;
constexpr double kFitEnd = 0.8;

double require_positive_dt(double dt)
{
    if (!(dt > 0.0))
        throw std::invalid_argument("MSD: dt (time between captured frames) must be > 0");
    return dt;
}
} // namespace

MSD::MSD(double dt, int freq, int window)
    : dt_(require_positive_dt(dt)), freq_(freq), window_(window), acc_(cpu::compute::MSD{window}.accumulator())
{
}

void MSD::on_snapshot(const cpu::FrameSnapshot& snap)
{
    const int n = snap.n_owned;
    gate_.require(n);

    // Snapshot position fields are double (widened from StorageReal at capture).

    input_.pack(scratch_, snap.tag, snap.x, snap.y, snap.z, n, snap.step, freq_ > 0 ? freq_ : 1);
    if (!snap.image.empty())
        input_.unwrap(scratch_, snap.box, snap.image);
    acc_.push(scratch_, dt_, cpu::cell_matrix(snap.box));
    ++n_frames_;
}

void MSD::finalize()
{
    outcome_.evaluate("msd", [this] {
        if (n_frames_ <= window_)
        {
            throw std::runtime_error(
                std::format("MSD: {} frames for lags 0..{}, which need {}. Lower `window` or run longer.", n_frames_,
                            window_, window_ + 1));
        }
        const cpu::compute::TimeCorrelation curve = acc_.finish();
        // Einstein D: molpy fits the curve; the relation D = slope / (2·dims)
        // is the composition molpy' Msd documents for the caller.
        const cpu::compute::LinearFitResult fit = cpu::compute::LinearFit{kFitStart, kFitEnd}.compute(curve);
        msd_curve_ = curve.values();
        lag_times_ = curve.lag_times();
        d_ = fit.slope / (2.0 * kDims);
    });
}

} // namespace ATV
